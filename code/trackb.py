"""
trackb.py - Track B: genetic AML subtype from blood smears, with and without unpaired
gene-expression knowledge (AML-Hehr images <-> MILE microarray, no shared patients).

Task: 5-class patient-level MIL (control, RUNX1::RUNX1T1, PML::RARA, CBFB::MYH11, NPM1).
Bridge (same labels, different patients):
  image control        <-> MILE Normal BM
  image RUNX1_RUNX1T1  <-> MILE AML t(8;21)
  image PML_RARA       <-> MILE AML t(15;17)
  image CBFB_MYH11     <-> MILE AML inv(16)
  image NPM1           <-> (no MILE label; not bridged, still classified)

Model: cell feature -> MLP -> z (unit, D) -> gated attention pooling -> bag embedding h (unit, D)
       -> linear head (5 classes)
Loss:  CE(bag)  +  lam_bridge * CE(softmax(h . B / tau), gene class of the bag)   [bridged classes only]
Banks (only the bank changes):
  none      no bridge loss
  gene      real MILE prototypes (Normal BM, t(8;21), t(15;17), inv(16))
  shuffled  MILE prototypes after shuffling sample labels
  random    Gaussian vectors with the gene bank's covariance
  wrongdx   B-ALL prototypes (ETV6-RUNX1, TCF3-PBX1, BCR-ABL1, Other B-ALL) mapped to the same slots
Budgets: labelled training patients per class in {all, 8, 4, 2}.
Two modes
  --mode budget : label-efficiency. Metrics: balanced accuracy, macro-F1, macro AUC, per-class recall.
                  (proto_acc = nearest-prototype accuracy against the model's OWN bank; it is trained
                  for directly, so it is NOT evidence of transfer.)
  --mode loco   : leave-one-class-out = the real transfer test. For each bridged class c, ALL image
                  labels of c are removed from training (and its bridge term). After training, test
                  patients of class c are assigned to the nearest prototype of the model's own bank.
                  heldout_retrieval = share assigned to slot c (chance 25%). Only a bank whose geometry
                  carries real molecular information should beat chance; shuffled / random / wrong-
                  disease banks show how much comes from elimination alone.

  python code\\trackb.py --backbone dinobloom_b --smoke
  python code\\trackb.py --backbone dinobloom_b
  python code\\trackb.py --backbone dinov2_b      (clean control: never saw AML-Hehr)
  python code\\trackb.py --backbone dinobloom_b --mode loco --repeats 2
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score

IMG_CLASSES = ["control", "RUNX1_RUNX1T1", "PML_RARA", "CBFB_MYH11", "NPM1"]
GENE_OF = {"control": "Normal BM", "RUNX1_RUNX1T1": "RUNX1-RUNX1T1", "PML_RARA": "PML-RARA",
           "CBFB_MYH11": "CBFB-MYH11"}
WRONG = ["ETV6-RUNX1", "TCF3-PBX1", "BCR-ABL1", "Other B-ALL"]  # wrong-disease bank, same 4 slots
BRIDGED = [c for c in IMG_CLASSES if c in GENE_OF]

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="dinobloom_b")
ap.add_argument("--features", default="features_aml")
ap.add_argument("--splits", default="data/aml_meta/aml_splits.csv")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--banks", nargs="+", default=["none", "gene", "shuffled", "random", "wrongdx"])
ap.add_argument("--budgets", nargs="+", default=["all", "8", "4", "2"])
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--dim", type=int, default=32)
ap.add_argument("--ngenes", type=int, default=2000)
ap.add_argument("--tau", type=float, default=0.1)
ap.add_argument("--lam_bridge", type=float, default=0.5)
ap.add_argument("--subbag", type=int, default=128)
ap.add_argument("--bags_per_step", type=int, default=10)
ap.add_argument("--steps_per_epoch", type=int, default=30)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--mode", default="budget", choices=["budget", "loco"])
ap.add_argument("--out", default="runs/trackb")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
if a.smoke:
    a.repeats, a.epochs, a.budgets = 1, 2, ["all", "2"]
od = os.path.join(a.out, a.backbone + ("_loco" if a.mode == "loco" else "") + ("_smoke" if a.smoke else ""))
os.makedirs(od, exist_ok=True)


# ------------------------------------------------------------------ gene banks
def rank_norm(X):
    r = X.argsort(1).argsort(1).astype(np.float32)
    return r / (X.shape[1] - 1) - 0.5


def build_banks():
    expr = pd.read_csv(os.path.join(a.mile_dir, "mile_expr_symbols.csv.gz"), index_col=0)
    lab = pd.read_csv(os.path.join(a.mile_dir, "mile_labels.csv")).set_index("sample").subtype
    gene_classes = [GENE_OF[c] for c in BRIDGED]
    keep = [s for s in expr.index if lab.get(s) in gene_classes + WRONG]
    X = rank_norm(expr.loc[keep].to_numpy(np.float32))
    y = np.array([lab[s] for s in keep])
    aml = np.isin(y, gene_classes)
    g = np.argsort(X[aml].var(0))[::-1][:a.ngenes]
    pca = PCA(n_components=a.dim, random_state=0).fit(X[aml][:, g])
    Z = pca.transform(X[:, g])

    def protos(classes, labels, Zs):
        P = np.stack([Zs[labels == c].mean(0) for c in classes])
        return P / np.linalg.norm(P, axis=1, keepdims=True)

    rng = np.random.RandomState(0)
    banks = {"gene": protos(gene_classes, y[aml], Z[aml]),
             "shuffled": protos(gene_classes, rng.permutation(y[aml]), Z[aml])}
    cov = np.cov(banks["gene"].T) + 1e-4 * np.eye(a.dim)
    R = rng.multivariate_normal(np.zeros(a.dim), cov, size=len(gene_classes))
    banks["random"] = R / np.linalg.norm(R, axis=1, keepdims=True)
    if all((y == c).any() for c in WRONG):
        banks["wrongdx"] = protos(WRONG, y, Z)
    counts = {c: int((y == c).sum()) for c in gene_classes}
    print(f"Gene bank from MILE {counts}; {a.dim}-d PCA on {a.ngenes} genes")
    return banks


# ------------------------------------------------------------------ data
X = np.load(os.path.join(a.features, a.backbone, "feats.npy")).astype(np.float32)
idx = pd.read_csv(os.path.join(a.features, a.backbone, "index.csv"))
sp = pd.read_csv(a.splits)
bag_cells = {s: np.where(idx.subject.to_numpy() == s)[0] for s in idx.subject.unique()}
bag_y = idx.groupby("subject").label.first().map({c: i for i, c in enumerate(IMG_CLASSES)}).to_dict()
K = len(IMG_CLASSES)
slot_of = {IMG_CLASSES.index(c): i for i, c in enumerate(BRIDGED)}  # image class id -> bank slot


def run_one(tr, va, te, bank, seed, heldout=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_cells = np.concatenate([bag_cells[s] for s in tr])
    mu, sd = X[tr_cells].mean(0), X[tr_cells].std(0) + 1e-6
    Xt = torch.from_numpy((X - mu) / sd).to(dev)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, a.dim))
            s.v, s.u, s.w = nn.Linear(a.dim, 32), nn.Linear(a.dim, 32), nn.Linear(32, 1)
            s.head = nn.Linear(a.dim, K)

        def forward(s, x):
            z = F.normalize(s.f(x), dim=1)
            att = torch.softmax(s.w(torch.tanh(s.v(z)) * torch.sigmoid(s.u(z))).squeeze(-1), 0)
            h = F.normalize((att.unsqueeze(-1) * z).sum(0), dim=0)
            return s.head(h), h

    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-4)
    B = torch.tensor(bank, dtype=torch.float32, device=dev) if bank is not None else None
    by_cls = {k: [s for s in tr if bag_y[s] == k] for k in range(K)}
    by_cls = {k: v for k, v in by_cls.items() if v}

    def bag_forward(s, train):
        c = bag_cells[s]
        if train:
            c = np.random.choice(c, min(a.subbag, len(c)), replace=False)
        return net(Xt[c])

    def eval_bags(ss):
        net.eval()
        with torch.no_grad():
            out = [bag_forward(s, False) for s in ss]
        P = torch.softmax(torch.stack([o[0] for o in out]), 1).cpu().numpy()
        H = torch.stack([o[1] for o in out]).cpu().numpy()
        return P, H

    best, state, bad = np.inf, None, 0
    yva = np.array([bag_y[s] for s in va])
    for ep in range(a.epochs):
        net.train()
        for _ in range(a.steps_per_epoch):
            ks = list(by_cls)
            batch = [np.random.choice(by_cls[ks[i % len(ks)]]) for i in range(a.bags_per_step)]
            loss = 0.0
            for s in batch:
                logit, h = bag_forward(s, True)
                y = torch.tensor(bag_y[s], device=dev)
                l = F.cross_entropy(logit.unsqueeze(0), y.unsqueeze(0))
                if B is not None and bag_y[s] in slot_of:
                    sim = (h @ B.T / a.tau).unsqueeze(0)
                    l = l + a.lam_bridge * F.cross_entropy(sim, torch.tensor([slot_of[bag_y[s]]], device=dev))
                loss = loss + l / len(batch)
            opt.zero_grad(); loss.backward(); opt.step()
        P, _ = eval_bags(va)
        vloss = -np.mean(np.log(P[np.arange(len(yva)), yva] + 1e-9))
        if vloss < best - 1e-4:
            best, bad, state = vloss, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state)
    P, H = eval_bags(te)
    yte = np.array([bag_y[s] for s in te])
    pred = P.argmax(1)
    res = dict(bacc=balanced_accuracy_score(yte, pred), macro_f1=f1_score(yte, pred, average="macro"),
               macro_auc=roc_auc_score(yte, P, multi_class="ovr", labels=list(range(K))))
    for k, rec in zip(IMG_CLASSES, recall_score(yte, pred, labels=list(range(K)), average=None, zero_division=0)):
        res[f"recall_{k}"] = rec
    # nearest-prototype assignment against the model's own bank ("none" -> real gene bank)
    G = bank if bank is not None else GENE_BANK
    nearest = (H @ G.T).argmax(1)
    seen = np.array([k in slot_of and k != heldout for k in yte])
    if seen.any():
        res["proto_acc"] = float(np.mean(nearest[seen] == np.array([slot_of[k] for k in yte[seen]])))
    if heldout is not None:
        hm = yte == heldout
        res["heldout_retrieval"] = float(np.mean(nearest[hm] == slot_of[heldout]))
        res["heldout_n"] = int(hm.sum())
    return res, P, yte


def main():
    global GENE_BANK
    banks = build_banks()
    GENE_BANK = banks["gene"]
    keys = sorted({(r, f) for r, f in zip(sp.repeat, sp.fold) if r < a.repeats})
    if a.smoke:
        keys = keys[:1]
    out_csv = os.path.join(od, "runs.csv")
    rows = []
    if a.resume and os.path.exists(out_csv):
        rows = pd.read_csv(out_csv).to_dict("records")
        done = {(int(r["repeat"]), int(r["fold"])) for r in rows}
        keys = [k for k in keys if k not in done]
        print(f"Resuming: {len(done)} splits done, {len(keys)} to run")
    print(f"{a.backbone}: {X.shape}, {len(bag_cells)} patients, {len(keys)} splits")
    t0 = time.time()
    for (r, f) in keys:
        s = sp[(sp.repeat == r) & (sp.fold == f)]
        tr_all = s[s.role == "train"].subject.tolist()
        va, te = s[s.role == "val"].subject.tolist(), s[s.role == "test"].subject.tolist()
        if a.mode == "loco":
            for c in BRIDGED:
                cid = IMG_CLASSES.index(c)
                tr = [x for x in tr_all if bag_y[x] != cid]
                va_c = [x for x in va if bag_y[x] != cid]
                for bname in a.banks:
                    if bname != "none" and bname not in banks:
                        continue
                    res, _, _ = run_one(tr, va_c, te, None if bname == "none" else banks[bname],
                                        seed=1000 * r + f, heldout=cid)
                    rows.append(dict(repeat=r, fold=f, heldout=c, bank=bname, **res))
                    print(f"  r{r} f{f} held-out {c:<14} {bname:<8} retrieval {res['heldout_retrieval']:.2f} "
                          f"(n={res['heldout_n']})  seen proto_acc {res.get('proto_acc', np.nan):.2f}  "
                          f"({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            continue
        for budget in a.budgets:
            rng = np.random.RandomState(500 * r + 10 * f + (0 if budget == "all" else int(budget)))
            if budget == "all":
                tr = tr_all
            else:
                tr = []
                for k in range(K):
                    pool = [x for x in tr_all if bag_y[x] == k]
                    tr += list(rng.choice(pool, min(int(budget), len(pool)), replace=False))
            for bname in a.banks:
                if bname != "none" and bname not in banks:
                    continue
                res, _, _ = run_one(tr, va, te, None if bname == "none" else banks[bname], seed=1000 * r + f)
                rows.append(dict(repeat=r, fold=f, budget=budget, bank=bname, n_train=len(tr), **res))
                print(f"  r{r} f{f} budget {budget:>3} {bname:<8} bacc {res['bacc']:.3f} F1 {res['macro_f1']:.3f} "
                      f"AUC {res['macro_auc']:.3f} proto_acc {res.get('proto_acc', np.nan):.2f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    df = pd.DataFrame(rows)
    if a.mode == "loco":
        lines = [f"Track B leave-one-class-out  backbone {a.backbone}  ({len(df[['repeat', 'fold']].drop_duplicates())} splits)",
                 "held-out retrieval = share of test patients of the never-labelled class that land on its own",
                 "prototype (chance 0.25). Mean over splits; [patients pooled]."]
        tab = {}
        for (c, b), g in df.groupby(["heldout", "bank"]):
            tab.setdefault(c, {})[b] = (f"{g.heldout_retrieval.mean():.2f} "
                                        f"[{np.average(g.heldout_retrieval, weights=g.heldout_n):.2f}]")
        tab = pd.DataFrame(tab).T
        lines.append(tab[[b for b in a.banks if b in tab.columns]].to_string())
        allc = {b: np.average(g.heldout_retrieval, weights=g.heldout_n) for b, g in df.groupby("bank")}
        lines.append("\nAll held-out classes pooled: " + "  ".join(f"{b} {allc[b]:.2f}" for b in a.banks if b in allc))
        g0 = df[df.bank == "gene"].set_index(["repeat", "fold", "heldout"]).heldout_retrieval
        for b in a.banks:
            if b in ("gene",) or b not in set(df.bank):
                continue
            d = g0 - df[df.bank == b].set_index(["repeat", "fold", "heldout"]).heldout_retrieval
            lines.append(f"gene - {b:<8}: {d.mean():+.2f}  (gene higher in {int((d > 0).sum())}, lower in {int((d < 0).sum())}, of {d.notna().sum()})")
        open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
        print("\n" + "\n".join(lines) + f"\nSaved to {od}")
        return
    lines = [f"Track B  backbone {a.backbone}  dim {a.dim}  lam_bridge {a.lam_bridge}  "
             f"({len(df[['repeat', 'fold']].drop_duplicates())} splits)"]
    rcols = [c for c in df.columns if c.startswith("recall_")]
    for budget in a.budgets:
        lines.append(f"\nBudget = {budget} labelled patients per class (mean +- SD over splits)")
        base = df[(df.budget == budget) & (df.bank == "none")].set_index(["repeat", "fold"])
        for bname in a.banks:
            g = df[(df.budget == budget) & (df.bank == bname)]
            if not len(g):
                continue
            txt = "  ".join(f"{m} {g[m].mean():.3f}+-{g[m].std():.3f}" for m in ("bacc", "macro_f1", "macro_auc"))
            txt += f"  proto_acc {g.proto_acc.mean():.2f}"
            if bname != "none" and len(base):
                d = g.set_index(["repeat", "fold"]).bacc - base.bacc
                txt += f"  | dBacc vs none {d.mean():+.3f} (wins {int((d > 0).sum())}/{d.notna().sum()})"
            lines.append(f"  {bname:<8} {txt}")
        lines.append("  recall per class: " + "  ".join(
            f"{b}:" + "/".join(f"{df[(df.budget == budget) & (df.bank == b)][c].mean():.2f}" for c in rcols)
            for b in a.banks if len(df[(df.budget == budget) & (df.bank == b)])))
    lines.append(f"  (recall order: {', '.join(c.replace('recall_', '') for c in rcols)}; proto_acc is trained for, not a transfer test)")
    open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\nSaved to {od}")


if __name__ == "__main__":
    main()
