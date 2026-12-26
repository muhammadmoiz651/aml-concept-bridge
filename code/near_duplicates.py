"""
near_duplicates.py - find near-identical cells across different patient groups (C-NMC).

Exact md5 duplicates were already removed by make_splits.py. Near duplicates (re-saved, slightly
shifted or re-compressed copies) are found here from frozen DinoBloom embeddings: any pair of cells
from DIFFERENT groups with cosine similarity above --thr is listed, and groups linked by such pairs
are reported, so the split can be checked before the final tables are made.

  python code\\near_duplicates.py --features features\\dinobloom_b --splits splits\\cnmc_splits.csv
Outputs runs/near_duplicates/pairs.csv and a printed summary (counts at several thresholds).
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="features/dinobloom_b")
ap.add_argument("--splits", default="splits/cnmc_splits.csv")
ap.add_argument("--thr", type=float, default=0.98)
ap.add_argument("--report", nargs="+", type=float, default=[0.95, 0.97, 0.98, 0.99, 0.995])
ap.add_argument("--out", default="runs/near_duplicates")
ap.add_argument("--root", help="image root (C-NMC folder): adds a pixel-level check of the linked pairs")
ap.add_argument("--link_thr", type=float, default=0.995, help="pairs at/above this cosine become subject links")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

X = np.load(os.path.join(a.features, "feats.npy")).astype(np.float32)
idx = pd.read_csv(os.path.join(a.features, "index.csv"))
sp = pd.read_csv(a.splits)
grp = idx.subject.map(dict(zip(sp.subject, sp.group))).to_numpy()
X = X - X.mean(0)
X /= np.linalg.norm(X, axis=1, keepdims=True)
lo = min(a.report + [a.thr])

pairs = []
B = 2048
for i0 in range(0, len(X), B):
    S = X[i0:i0 + B] @ X.T  # (b, N)
    for bi in range(S.shape[0]):
        i = i0 + bi
        j = np.where(S[bi, i + 1:] >= lo)[0] + i + 1
        j = j[grp[j] != grp[i]]
        for jj in j:
            pairs.append((i, jj, float(S[bi, jj])))
df = pd.DataFrame(pairs, columns=["i", "j", "cos"])
if len(df):
    df["path_i"], df["path_j"] = idx.path.iloc[df.i].values, idx.path.iloc[df.j].values
    df["group_i"], df["group_j"] = grp[df.i], grp[df.j]
    df["label_i"], df["label_j"] = idx.label.iloc[df.i].values, idx.label.iloc[df.j].values
df.to_csv(os.path.join(a.out, "pairs.csv"), index=False)

print(f"Cells {len(X):,}, groups {len(set(grp))}. Cross-group pairs by cosine threshold:")
for t in sorted(a.report):
    d = df[df.cos >= t]
    links = d[["group_i", "group_j"]].apply(lambda r: tuple(sorted(r)), axis=1).value_counts() if len(d) else []
    print(f"  cos >= {t:.3f}: {len(d):>6} pairs, {len(links):>4} group pairs"
          + (f", label-discordant pairs {int((d.label_i != d.label_j).sum())}" if len(d) else ""))
d = df[df.cos >= a.thr]
if len(d):
    top = d.groupby(["group_i", "group_j"]).cos.agg(["size", "max"]).sort_values("size", ascending=False).head(15)
    print(f"\nTop linked group pairs at cos >= {a.thr} (n pairs, max cos):\n{top.to_string()}")
# subject links for make_splits.py (--links), with an optional pixel check
L = df[df.cos >= a.link_thr].copy()
if len(L):
    L["subject_i"], L["subject_j"] = idx.subject.iloc[L.i].values, idx.subject.iloc[L.j].values
    if a.root:
        from PIL import Image
        diffs = []
        for pi, pj in zip(L.path_i, L.path_j):
            A = np.asarray(Image.open(os.path.join(a.root, pi)).convert("RGB"), dtype=np.float32)
            Bm = np.asarray(Image.open(os.path.join(a.root, pj)).convert("RGB"), dtype=np.float32)
            diffs.append(float(np.abs(A - Bm).mean()) if A.shape == Bm.shape else np.nan)
        L["mean_abs_pixel_diff"] = diffs
        print(f"\nPixel check of {len(L)} linked pairs (0 = identical, 0-255 scale): "
              f"median {np.nanmedian(diffs):.2f}, max {np.nanmax(diffs):.2f}")
    L.to_csv(os.path.join(a.out, "links.csv"), index=False)
    lk = L.groupby(["subject_i", "subject_j"]).size()
    print(f"Subject links at cos >= {a.link_thr} (-> links.csv for make_splits.py --links):\n{lk.to_string()}")
print(f"\nSaved {a.out}/pairs.csv")
