"""
cross_modal.py - Step 8 (Track A): does gene-expression knowledge help the blood-smear model?

Bridge (shared label space, no patient pairing)
  image side : C-NMC cells, label ALL vs HEM (normal B precursors)
  gene side  : MILE microarray, 6 B-ALL subtypes + Normal BM (74 healthy marrow samples)
  ALL  <-> any B-ALL subtype prototype      HEM <-> Normal BM prototype

Gene bank
  MILE samples are rank-normalised, the top-2000 variance genes are reduced with PCA to D dims,
  and each class mean becomes one prototype (unit length). The bank is FROZEN.

Image model (per cell)
  DinoBloom-B feature -> MLP -> z (D dims, unit length) -> logit (ALL vs HEM)
  loss = BCE(cell)                                   # cell inherits its patient's label
       + lam_align  * MSE(z, softmax(z.B/tau) . B)    # z must be explained by the bank (paper's L_align)
       + lam_bridge * BCE(1 - attention mass on the "normal" prototype, y)   # the label bridge

Banks compared (same size, same loss, only the bank changes) = negative controls
  none      lam_align = lam_bridge = 0 (plain MLP)
  gene      real MILE B-ALL subtype + Normal BM prototypes
  morph     k-means centroids of the TRAINING image embeddings (what the rejected V3 used)
  random    Gaussian vectors with the gene bank's covariance
  shuffled  gene prototypes after shuffling MILE labels (destroys class structure)
  aml       wrong disease: MILE AML t(8;21) / t(15;17) / inv(16) + Normal BM

Label budgets: training patients per class in {all, 16, 8, 4} -- a prior should matter most
when image labels are scarce. Evaluation: cell AUC, patient AUC (mean cell probability),
patient balanced accuracy at a validation-chosen threshold.

  python code\\cross_modal.py --smoke
  python code\\cross_modal.py
Outputs: runs/step8_crossmodal/runs.csv and summary.txt
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

BALL6 = ["ETV6-RUNX1", "TCF3-PBX1", "BCR-ABL1", "KMT2A-r", "High hyperdiploid", "Other B-ALL"]
AML3 = ["RUNX1-RUNX1T1", "PML-RARA", "CBFB-MYH11"]

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="dinobloom_b")
ap.add_argument("--features", default="features")
ap.add_argument("--splits", default="splits/cnmc_splits.csv")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--banks", nargs="+", default=["none", "gene", "morph", "random", "shuffled", "aml"])
ap.add_argument("--budgets", nargs="+", default=["all", "16", "8", "4"])
ap.add_argument("--repeats", type=int, default=3, help="CV repeats used (each has 5 folds)")
ap.add_argument("--dim", type=int, default=32)
ap.add_argument("--ngenes", type=int, default=2000)
ap.add_argument("--tau", type=float, default=0.1)
ap.add_argument("--lam_align", type=float, default=0.1)
ap.add_argument("--lam_bridge", type=float, default=0.5)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--out", default="runs/step8_crossmodal")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--resume", action="store_true", help="skip (repeat, fold) already in runs.csv")
a = ap.parse_args()
if a.smoke:
    a.repeats, a.epochs, a.budgets = 1, 3, ["all", "4"]
od = a.out + ("_smoke" if a.smoke else "")
os.makedirs(od, exist_ok=True)


# ------------------------------------------------------------------ gene banks (numpy only)
def rank_norm(X):
    r = X.argsort(1).argsort(1).astype(np.float32)
    return r / (X.shape[1] - 1) - 0.5


def build_banks(mile_dir, dim, ngenes, seed=0):
    expr = pd.read_csv(os.path.join(mile_dir, "mile_expr_symbols.csv.gz"), index_col=0)
    lab = pd.read_csv(os.path.join(mile_dir, "mile_labels.csv")).set_index("sample").subtype
    keep = [s for s in expr.index if lab.get(s) in BALL6 + ["Normal BM"] + AML3]
    X = rank_norm(expr.loc[keep].to_numpy(np.float32))
    y = np.array([lab[s] for s in keep])
    ball = np.isin(y, BALL6 + ["Normal BM"])
    g = np.argsort(X[ball].var(0))[::-1][:ngenes]  # genes chosen on ALL + normal samples only
    pca = PCA(n_components=dim, random_state=seed).fit(X[ball][:, g])
    Z = pca.transform(X[:, g])

    def protos(classes, labels, Zs):
        P = np.stack([Zs[labels == c].mean(0) for c in classes])
        return P / np.linalg.norm(P, axis=1, keepdims=True)

    banks = {}
    gene_classes = BALL6 + ["Normal BM"]
    banks["gene"] = (protos(gene_classes, y[ball], Z[ball]), gene_classes.index("Normal BM"))
    rng = np.random.RandomState(seed)
    ysh = rng.permutation(y[ball])
    banks["shuffled"] = (protos(gene_classes, ysh, Z[ball]), gene_classes.index("Normal BM"))
    cov = np.cov(banks["gene"][0].T) + 1e-4 * np.eye(dim)
    R = rng.multivariate_normal(np.zeros(dim), cov, size=len(gene_classes))
    banks["random"] = (R / np.linalg.norm(R, axis=1, keepdims=True), len(gene_classes) - 1)
    aml_classes = AML3 + ["Normal BM"]
    if all((y == c).any() for c in aml_classes):
        banks["aml"] = (protos(aml_classes, y, Z), aml_classes.index("Normal BM"))
    sep = np.linalg.norm(banks["gene"][0][:-1] - banks["gene"][0][-1], axis=1)
    print(f"Gene bank: {len(gene_classes)} prototypes in {dim}-d PCA space; "
          f"distance ALL-subtype -> Normal BM: {sep.min():.2f}..{sep.max():.2f}")
    return banks


def morph_bank(Ztr, ytr, k, seed):
    """k-means centroids of training image embeddings; the 'normal' slot = most HEM-rich centroid."""
    km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(Ztr)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    hem_frac = [np.mean(ytr[km.labels_ == j] == 0) if (km.labels_ == j).any() else 0 for j in range(k)]
    return C, int(np.argmax(hem_frac))


# ------------------------------------------------------------------ image data
def load_image_data():
    X = np.load(os.path.join(a.features, a.backbone, "feats.npy")).astype(np.float32)
    idx = pd.read_csv(os.path.join(a.features, a.backbone, "index.csv"))
    sp = pd.read_csv(a.splits)
    idx["group"] = idx.subject.map(dict(zip(sp.subject, sp.group)))
    return X, idx, sp.drop_duplicates(["repeat", "fold", "group"])


def metrics(idx_te, p, thr):
    d = idx_te.assign(prob=p)
    pt = d.groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
    return dict(cell_auc=roc_auc_score(d.label, d.prob), patient_auc=roc_auc_score(pt.label, pt.prob),
                patient_bacc=balanced_accuracy_score(pt.label, (pt.prob >= thr).astype(int)))


# ------------------------------------------------------------------ training (torch)
def run_one(X, idx, tr_g, va_g, te_g, bank, normal_idx, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    grp = idx.group.to_numpy(); y = idx.label.to_numpy().astype(np.float32)
    tr, va, te = np.isin(grp, tr_g), np.isin(grp, va_g), np.isin(grp, te_g)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xt = torch.from_numpy((X - mu) / sd).to(dev); yt = torch.from_numpy(y).to(dev)

    net = nn.ModuleDict(dict(f=nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.25),
                                             nn.Linear(256, a.dim)),
                             h=nn.Linear(a.dim, 1))).to(dev)
    use_bank = bank is not None
    if use_bank:
        B = torch.tensor(bank, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def forward(ix):
        z = F.normalize(net["f"](Xt[ix]), dim=1)
        return z, net["h"](z).squeeze(-1)

    tri = np.where(tr)[0]
    pos, neg = tri[y[tri] == 1], tri[y[tri] == 0]
    best, state, bad = np.inf, None, 0
    steps = max(20, len(tri) // 256)
    for ep in range(a.epochs):
        net.train()
        for _ in range(steps):
            ix = np.concatenate([np.random.choice(pos, 128), np.random.choice(neg, 128)])  # balanced
            z, logit = forward(ix)
            loss = F.binary_cross_entropy_with_logits(logit, yt[ix])
            if use_bank:
                att = torch.softmax(z @ B.T / a.tau, dim=1)
                loss = loss + a.lam_align * F.mse_loss(z, att @ B)
                p_all = (1 - att[:, normal_idx]).clamp(1e-5, 1 - 1e-5)
                loss = loss + a.lam_bridge * F.binary_cross_entropy(p_all, yt[ix])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            _, lv = forward(np.where(va)[0])
            vloss = F.binary_cross_entropy_with_logits(lv, yt[va]).item()
        if vloss < best - 1e-4:
            best, bad, state = vloss, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        pv = torch.sigmoid(forward(np.where(va)[0])[1]).cpu().numpy()
        pt = torch.sigmoid(forward(np.where(te)[0])[1]).cpu().numpy()
    dv = idx[va].assign(prob=pv).groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
    if dv.label.nunique() > 1:
        fpr, tpr, th = roc_curve(dv.label, dv.prob)
        thr = float(np.clip(th[np.argmax(tpr - fpr)], 0.01, 0.99))
    else:
        thr = 0.5
    return metrics(idx[te], pt, thr)


def train_embeddings_for_morph(X, idx, tr_g):
    """Cheap image embedding for the morph bank: PCA of training cells to the same dim."""
    tr = idx.group.isin(tr_g).to_numpy()
    pca = PCA(n_components=a.dim, random_state=0).fit(X[tr])
    return pca.transform(X[tr]), idx.label.to_numpy()[tr]


def main():
    banks = build_banks(a.mile_dir, a.dim, a.ngenes)
    X, idx, gs = load_image_data()
    keys = sorted({(r, f) for r, f in zip(gs.repeat, gs.fold) if 0 <= r < a.repeats}) + [(-1, 0)]
    if a.smoke:
        keys = keys[:1]
    rows, t0 = [], time.time()
    out_csv = os.path.join(od, "runs.csv")
    if a.resume and os.path.exists(out_csv):
        rows = pd.read_csv(out_csv).to_dict("records")
        done = {(int(r["repeat"]), int(r["fold"])) for r in rows}
        keys = [k for k in keys if k not in done]
        print(f"Resuming: {len(done)} splits already done, {len(keys)} to run")
    for (r, f) in keys:
        s = gs[(gs.repeat == r) & (gs.fold == f)]
        tr_all = s[s.role == "train"]; va_g = s[s.role == "val"].group.tolist(); te_g = s[s.role == "test"].group.tolist()
        for budget in a.budgets:
            rng = np.random.RandomState(1000 * (r + 2) + 10 * f + len(budget))
            if budget == "all":
                tr_g = tr_all.group.tolist()
            else:
                n = int(budget)
                tr_g = []
                for lab in (0, 1):
                    gl = tr_all[tr_all.label == lab].group.tolist()
                    tr_g += list(rng.choice(gl, min(n, len(gl)), replace=False))
            for bname in a.banks:
                if bname == "none":
                    bank, nidx = None, 0
                elif bname == "morph":
                    Ztr, ytr = train_embeddings_for_morph(X, idx, tr_g)
                    bank, nidx = morph_bank(Ztr, ytr, len(banks["gene"][0]), seed=r if r >= 0 else 99)
                elif bname in banks:
                    bank, nidx = banks[bname]
                else:
                    continue
                m = run_one(X, idx, tr_g, va_g, te_g, bank, nidx, seed=100 * (r + 2) + f)
                rows.append(dict(repeat=r, fold=f, budget=budget, bank=bname, n_train_groups=len(tr_g), **m))
                print(f"  r{r:>2} f{f} budget {budget:>3} {bname:<8} cellAUC {m['cell_auc']:.3f} "
                      f"patAUC {m['patient_auc']:.3f} patBacc {m['patient_bacc']:.3f}  ({time.time() - t0:.0f}s)",
                      flush=True)
        pd.DataFrame(rows).to_csv(out_csv, index=False)  # save as we go

    df = pd.DataFrame(rows)
    cv, ho = df[df.repeat >= 0], df[df.repeat < 0]
    lines = [f"Cross-modal Track A  ({time.time() - t0:.0f}s)  backbone {a.backbone}  dim {a.dim}  "
             f"lam_align {a.lam_align}  lam_bridge {a.lam_bridge}"]
    for budget in a.budgets:
        lines.append(f"\nBudget = {budget} training patients per class   (CV mean +- SD | official hold-out)")
        base = cv[(cv.budget == budget) & (cv.bank == "none")].set_index(["repeat", "fold"])
        for bname in a.banks:
            g = cv[(cv.budget == budget) & (cv.bank == bname)]
            h = ho[(ho.budget == budget) & (ho.bank == bname)]
            if not len(g):
                continue
            txt = "  ".join(f"{m} {g[m].mean():.3f}+-{g[m].std():.3f}" for m in ("cell_auc", "patient_auc", "patient_bacc"))
            if bname != "none" and len(base):
                d = g.set_index(["repeat", "fold"]).cell_auc - base.cell_auc
                txt += f"  | dCellAUC vs none {d.mean():+.3f} (wins {int((d > 0).sum())}/{d.notna().sum()})"
            if len(h):
                txt += f"  | hold-out cellAUC {h.cell_auc.iloc[0]:.3f} patAUC {h.patient_auc.iloc[0]:.3f}"
            lines.append(f"  {bname:<8} {txt}")
    open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\nSaved to {od}")


if __name__ == "__main__":
    main()
