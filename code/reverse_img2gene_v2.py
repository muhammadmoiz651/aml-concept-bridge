"""
reverse_img2gene.py - the reverse direction (image -> gene): does unpaired blood-smear knowledge
improve a gene-expression AML subtype classifier?

Mirror of trackb.py with the roles swapped.
Task  : 4-class AML subtype from microarray (HOVON GSE14468: NPM1, RUNX1-RUNX1T1, CBFB-MYH11, PML-RARA),
        stratified 5-fold CV x repeats, label budgets per class {all, 8, 4, 2}.
        External test: MILE GSE13159 samples of the 3 shared fusion classes (no NPM1 label in MILE).
Bridge: same labels, different patients (no pairing):
          HOVON NPM1          <-> AML-Hehr NPM1 patients
          HOVON RUNX1-RUNX1T1 <-> AML-Hehr RUNX1_RUNX1T1
          HOVON CBFB-MYH11    <-> AML-Hehr CBFB_MYH11
          HOVON PML-RARA      <-> AML-Hehr PML_RARA
Model : genes -> MLP -> z (unit, D) -> linear head (4 classes)
Loss  : CE(head)  +  lam_bridge * CE(softmax(z . B / tau), class)
Banks (only the bank changes):
  none      no bridge loss
  image     real image prototypes (frozen backbone, patient means -> PCA to D -> class means)
  shuffled  image prototypes after shuffling patient labels
  random    Gaussian vectors with the image bank's covariance
  permuted  real image prototypes assigned to the wrong classes (cyclic shift): right geometry,
            wrong correspondence
Gene preprocessing: rank normalisation per sample; top-N variance genes chosen on the training fold only;
standardised with training statistics. Fixed epochs (no early stopping) so that small budgets do not need a
validation set; identical seeds and budget subsamples for every bank.

  python code\\reverse_img2gene.py --backbone dinobloom_b --smoke
  python code\\reverse_img2gene.py --backbone dinobloom_b
  python code\\reverse_img2gene.py --backbone dinov2_b      (image encoder that never saw AML-Hehr)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

GENE_CLASSES = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
IMG_OF = {"NPM1": "NPM1", "RUNX1-RUNX1T1": "RUNX1_RUNX1T1", "CBFB-MYH11": "CBFB_MYH11", "PML-RARA": "PML_RARA"}
MILE_SHARED = ["RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="dinobloom_b")
ap.add_argument("--features", default="features_aml")
ap.add_argument("--hovon_dir", default="data/hovon")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--banks", nargs="+", default=["none", "image", "shuffled", "random", "permuted"])
ap.add_argument("--budgets", nargs="+", default=["all", "8", "4", "2"])
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--dim", type=int, default=32)
ap.add_argument("--ngenes", type=int, default=2000)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--tau", type=float, default=0.1)
ap.add_argument("--lam_bridge", type=float, default=0.5)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--out", default="runs/reverse_img2gene_v2")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
if a.smoke:
    a.repeats, a.epochs, a.budgets = 1, 20, ["all", "2"]
od = os.path.join(a.out, a.backbone + ("_smoke" if a.smoke else ""))
os.makedirs(od, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() // 2))
K = len(GENE_CLASSES)


def rank_norm(X):  # average ranks: tied values get the same rank on every machine
    r = pd.DataFrame(X).rank(axis=1, method="average").to_numpy(np.float32) - 1
    return r / (X.shape[1] - 1) - 0.5


# ------------------------------------------------------------------ gene data
def load(d, name):
    e = pd.read_csv(os.path.join(d, f"{name}_expr_symbols.csv.gz"), index_col=0)
    l = pd.read_csv(os.path.join(d, f"{name}_labels.csv")).set_index("sample").subtype
    return e, l


he, hl = load(a.hovon_dir, "hovon")
me, ml = load(a.mile_dir, "mile")
common = sorted(set(he.columns) & set(me.columns))
hid = [s for s in he.index if hl.get(s) in GENE_CLASSES]
mid = [s for s in me.index if ml.get(s) in MILE_SHARED]
XH = rank_norm(he.loc[hid, common].to_numpy(np.float32))
yH = np.array([GENE_CLASSES.index(hl[s]) for s in hid])
XM = rank_norm(me.loc[mid, common].to_numpy(np.float32))
yM = np.array([GENE_CLASSES.index(ml[s]) for s in mid])
print(f"HOVON {dict(zip(GENE_CLASSES, np.bincount(yH, minlength=K).tolist()))} | "
      f"MILE external {dict(zip(MILE_SHARED, [int((yM == GENE_CLASSES.index(c)).sum()) for c in MILE_SHARED]))} | "
      f"shared genes {len(common)}")


# ------------------------------------------------------------------ image banks
def build_banks():
    F_ = np.load(os.path.join(a.features, a.backbone, "feats.npy")).astype(np.float32)
    idx = pd.read_csv(os.path.join(a.features, a.backbone, "index.csv"))
    F_ = (F_ - F_.mean(0)) / (F_.std(0) + 1e-6)
    want = [IMG_OF[c] for c in GENE_CLASSES]
    pats, plab = [], []
    for s, g in idx.groupby("subject"):
        if g.label.iloc[0] in want:
            pats.append(F_[g.index.to_numpy()].mean(0))
            plab.append(want.index(g.label.iloc[0]))
    P, plab = np.stack(pats), np.array(plab)
    Z = PCA(n_components=min(a.dim, len(P) - 1), random_state=0).fit_transform(P)
    if Z.shape[1] < a.dim:
        Z = np.pad(Z, ((0, 0), (0, a.dim - Z.shape[1])))

    def protos(lab):
        B = np.stack([Z[lab == k].mean(0) for k in range(K)])
        return B / np.linalg.norm(B, axis=1, keepdims=True)

    rng = np.random.RandomState(0)
    banks = {"image": protos(plab), "shuffled": protos(rng.permutation(plab))}
    cov = np.cov(banks["image"].T) + 1e-4 * np.eye(a.dim)
    R = rng.multivariate_normal(np.zeros(a.dim), cov, size=K)
    banks["random"] = R / np.linalg.norm(R, axis=1, keepdims=True)
    banks["permuted"] = np.roll(banks["image"], 1, axis=0)
    print(f"Image bank from {a.backbone}: patients per class "
          f"{dict(zip(GENE_CLASSES, np.bincount(plab, minlength=K).tolist()))}")
    return banks


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(s, d_in):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d_in, a.hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(a.hidden, a.dim))
        s.head = nn.Linear(a.dim, K)

    def forward(s, x):
        z = F.normalize(s.enc(x), dim=1)
        return z, s.head(z)


def run_one(tr, te, bank, seed):
    g = np.argsort(XH[tr].var(0))[::-1][:a.ngenes]
    mu, sd = XH[tr][:, g].mean(0), XH[tr][:, g].std(0) + 1e-6
    prep = lambda X: torch.tensor((X[:, g] - mu) / sd, dtype=torch.float32)
    xtr, ytr = prep(XH[tr]), torch.tensor(yH[tr])
    torch.manual_seed(seed)
    net = Net(len(g))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    B = None if bank is None else torch.tensor(bank, dtype=torch.float32)
    w = torch.tensor(len(ytr) / (K * np.bincount(yH[tr], minlength=K).clip(1)), dtype=torch.float32)
    for _ in range(a.epochs):
        net.train()
        z, lo = net(xtr)
        loss = F.cross_entropy(lo, ytr, weight=w)
        if B is not None:
            loss = loss + a.lam_bridge * F.cross_entropy(z @ B.T / a.tau, ytr, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        ph = F.softmax(net(prep(XH[te]))[1], 1).numpy()
        pm = F.softmax(net(prep(XM))[1], 1).numpy()
    yt, pr = yH[te], ph.argmax(1)
    shared = [GENE_CLASSES.index(c) for c in MILE_SHARED]
    try:
        auc = roc_auc_score(yt, ph, multi_class="ovr", average="macro")
    except ValueError:
        auc = np.nan
    return dict(bal_acc=balanced_accuracy_score(yt, pr), macro_f1=f1_score(yt, pr, average="macro"), macro_auc=auc,
                **{f"recall_{c}": r for c, r in zip(GENE_CLASSES, recall_score(yt, pr, labels=list(range(K)),
                                                                                average=None, zero_division=0))},
                ext_mile_bal_acc=recall_score(yM, pm.argmax(1), labels=shared, average="macro", zero_division=0))


# ------------------------------------------------------------------ main
banks = build_banks()
rows, t0 = [], time.time()
for r in range(a.repeats):
    skf = StratifiedKFold(5, shuffle=True, random_state=3000 + r)
    for f, (tr_all, te) in enumerate(skf.split(XH, yH)):
        for bud in a.budgets:
            rng = np.random.RandomState(10000 + 100 * r + 10 * f + (0 if bud == "all" else int(bud)))
            if bud == "all":
                tr = tr_all
            else:
                tr = np.concatenate([rng.choice(tr_all[yH[tr_all] == k], min(int(bud), (yH[tr_all] == k).sum()),
                                                replace=False) for k in range(K)])
            for bk in a.banks:
                res = run_one(tr, te, None if bk == "none" else banks[bk], seed=r * 100 + f)
                rows.append(dict(repeat=r, fold=f, budget=bud, bank=bk, n_train=len(tr), **res))
        print(f"  repeat {r} fold {f} done ({time.time() - t0:.0f}s)")
        if a.smoke:
            break

df = pd.DataFrame(rows)
df.to_csv(os.path.join(od, "runs.csv"), index=False)

lines = [f"Reverse direction (image -> gene), backbone {a.backbone}; HOVON 4-class CV "
         f"{a.repeats}x5, external MILE (3 fusion classes). Paired Wilcoxon vs 'none' over (repeat, fold)."]
for bud in a.budgets:
    d = df[df.budget == bud]
    base = d[d.bank == "none"].set_index(["repeat", "fold"])
    lines.append(f"\nBudget {bud} per class (n_train ~{int(d.n_train.mean())})")
    lines.append(f"  {'bank':9s} {'bal_acc':>15s} {'macro_auc':>15s} {'ext_MILE':>15s}   d_bal_acc   p     d_ext   p")
    for bk in a.banks:
        x = d[d.bank == bk].set_index(["repeat", "fold"])
        s = lambda c: f"{x[c].mean():.3f}+-{x[c].std():.3f}"
        txt = f"  {bk:9s} {s('bal_acc'):>15s} {s('macro_auc'):>15s} {s('ext_mile_bal_acc'):>15s}"
        if bk != "none":
            for c in ("bal_acc", "ext_mile_bal_acc"):
                dd = (x[c] - base.loc[x.index, c]).to_numpy()
                p = wilcoxon(dd).pvalue if len(dd) > 1 and np.any(dd != 0) else 1.0
                txt += f"   {dd.mean():+.3f} {p:.3f}"
        lines.append(txt)
open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\nSaved {od}/runs.csv and summary.txt ({time.time() - t0:.0f}s)")
