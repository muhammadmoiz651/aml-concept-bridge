"""
backbone_probe.py - Step 4: compare frozen backbones with a linear probe and kNN.

For every backbone in --backbones and every split in splits/cnmc_splits.csv:
  * cell level   : logistic regression (C picked on the val subjects) and cosine kNN
  * patient level: mean predicted probability of all cells of a group -> ALL vs HEM
Main CV = repeats 0..4 x 5 folds (25 runs); repeat -1 = official prelim hold-out.

Outputs (in --out):
  probe_runs.csv     one row per backbone x method x repeat x fold
  probe_summary.csv  mean +- SD over the 25 CV runs, plus the official hold-out
  probe_preds/<backbone>_<method>.csv  per-cell test predictions (for later stats)

  python code\\backbone_probe.py --backbones resnet50 dinobloom_s dinobloom_b dinobloom_l
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", required=True)
ap.add_argument("--features", default="features")
ap.add_argument("--splits", default="splits/cnmc_splits.csv")
ap.add_argument("--out", default="runs/step4_probe")
ap.add_argument("--Cs", nargs="+", type=float, default=[0.001, 0.01, 0.1, 1.0])
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--max_runs", type=int, default=0, help="debug: stop after this many splits")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "probe_preds"), exist_ok=True)

sp = pd.read_csv(a.splits)
role_of = {k: dict(zip(g.subject, g.role)) for k, g in sp.groupby(["repeat", "fold"])}
group_of = dict(zip(sp.subject, sp.group))
keys = sorted(role_of, key=lambda k: (k[0] < 0, k))
if a.max_runs:
    keys = keys[:a.max_runs]


def metrics(y, p, prefix):
    yhat = (p >= 0.5).astype(int)
    return {f"{prefix}_auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            f"{prefix}_bacc": balanced_accuracy_score(y, yhat),
            f"{prefix}_f1": f1_score(y, yhat, average="macro"),
            f"{prefix}_mcc": matthews_corrcoef(y, yhat)}


rows = []
for bb in a.backbones:
    X = np.load(os.path.join(a.features, bb, "feats.npy"))
    idx = pd.read_csv(os.path.join(a.features, bb, "index.csv"))
    y = idx.label.astype(int).to_numpy()
    idx["group"] = idx.subject.map(group_of)
    if idx.group.isna().any():
        raise SystemExit(f"{bb}: {idx.group.isna().sum()} cells have no split entry - wrong manifest?")
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)  # for cosine kNN
    preds = {"logreg": [], "knn": []}
    t0 = time.time()
    for (r, f) in keys:
        role = idx.subject.map(role_of[(r, f)]).to_numpy()
        tr, va, te = role == "train", role == "val", role == "test"
        sc = StandardScaler().fit(X[tr])
        Xtr, Xva, Xte = sc.transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])

        # logistic regression, C chosen by val balanced accuracy
        best = None
        for C in a.Cs:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, y[tr])
            s = balanced_accuracy_score(y[va], m.predict(Xva))
            if best is None or s > best[0]:
                best = (s, C)
        trva = tr | va
        sc2 = StandardScaler().fit(X[trva])
        lr = LogisticRegression(C=best[1], class_weight="balanced", max_iter=3000).fit(sc2.transform(X[trva]), y[trva])
        p_lr = lr.predict_proba(sc2.transform(X[te]))[:, 1]

        knn = KNeighborsClassifier(n_neighbors=a.k, metric="cosine", weights="distance").fit(Xn[trva], y[trva])
        p_knn = knn.predict_proba(Xn[te])[:, 1]

        for meth, p, extra in (("logreg", p_lr, {"C": best[1]}), ("knn", p_knn, {})):
            d = idx.loc[te, ["path", "subject", "group", "label"]].copy()
            d["prob"], d["repeat"], d["fold"] = p, r, f
            preds[meth].append(d)
            pt = d.groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
            row = dict(backbone=bb, method=meth, repeat=r, fold=f, n_test_cells=int(te.sum()),
                       n_test_groups=len(pt), **extra)
            row.update(metrics(d.label.to_numpy(), p, "cell"))
            row.update(metrics(pt.label.to_numpy(), pt.prob.to_numpy(), "patient"))
            rows.append(row)
        print(f"  {bb} repeat {r} fold {f}  C={best[1]}  cell AUC lr={rows[-2]['cell_auc']:.3f} "
              f"knn={rows[-1]['cell_auc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    for meth, lst in preds.items():
        pd.concat(lst).to_csv(os.path.join(a.out, "probe_preds", f"{bb}_{meth}.csv"), index=False)

runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(a.out, "probe_runs.csv"), index=False)
mcols = [c for c in runs.columns if c.startswith(("cell_", "patient_"))]
cv = runs[runs.repeat >= 0].groupby(["backbone", "method"])[mcols].agg(["mean", "std"])
cv.columns = [f"{m}_{s}" for m, s in cv.columns]
hold = runs[runs.repeat < 0].set_index(["backbone", "method"])[mcols].add_prefix("holdout_")
summ = cv.join(hold)
summ.to_csv(os.path.join(a.out, "probe_summary.csv"))

show = ["cell_auc", "cell_bacc", "cell_mcc", "patient_auc", "patient_bacc"]
print("\n5x5 CV, mean +- SD (cell = per image, patient = per subject group):")
for (bb, meth), r in summ.iterrows():
    txt = "  ".join(f"{c} {r[c + '_mean']:.3f}+-{r[c + '_std']:.3f}" for c in show)
    print(f"{bb:<12} {meth:<6} {txt}")
if len(hold):
    print("\nOfficial hold-out (train on official training subjects -> test on preliminary-phase subjects):")
    for (bb, meth), r in summ.iterrows():
        print(f"{bb:<12} {meth:<6} " + "  ".join(f"{c} {r['holdout_' + c]:.3f}" for c in show))
print(f"\nSaved to {a.out}")
