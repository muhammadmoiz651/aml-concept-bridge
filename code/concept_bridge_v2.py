"""
concept_bridge.py - pre-registered zero-label transfer through named cell-type concepts
(plan: concept_bridge_prereg.md, fixed 2026-11-03).

Image side : LMU cell-type detector (logistic regression on frozen features) -> per-patient concept composition of AML-Hehr.
Gene side  : fixed marker-gene signatures -> per-sample concept scores (HOVON, MILE).
Gene->image: classify AML-Hehr patients with HOVON class profiles only (no image subtype labels).
Image->gene: classify HOVON / MILE samples with AML-Hehr class profiles only (no gene subtype labels).
Null       : 1000 random gene sets of the same sizes; patient bootstrap CI.

  python code\\concept_bridge.py --backbone dinobloom_b
  python code\\concept_bridge.py --backbone dinov2_b
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

CONCEPTS = {  # concept: (LMU classes, marker genes) - fixed in the pre-registration
    "blast": (["MYO", "MOB"], ["CD34", "PROM1", "SPINK2", "KIT"]),
    "promyelocyte": (["PMO", "PMB"], ["MPO", "ELANE", "AZU1", "PRTN3", "CTSG"]),
    "myelocyte": (["MYB", "MMZ"], ["LTF", "CAMP", "LCN2", "CEACAM8", "MMP8"]),
    "neutrophil": (["NGS", "NGB"], ["FCGR3B", "CXCR2", "CSF3R", "FPR1", "MME"]),
    "monocyte": (["MON"], ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]),
    "eosinophil": (["EOS"], ["CLC", "PRG2", "EPX", "IL5RA", "CCR3"]),
    "basophil": (["BAS"], ["HDC", "MS4A2", "CPA3", "ENPP3"]),
    "lymphocyte": (["LYT", "LYA"], ["CD3E", "CD3D", "CD2", "MS4A1", "CD79A"]),
    "erythroblast": (["EBO"], ["GYPA", "ALAS2", "KLF1", "EPB42"]),
}
CN = list(CONCEPTS)
AML4 = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
IMG_OF = {"NPM1": "NPM1", "RUNX1-RUNX1T1": "RUNX1_RUNX1T1", "CBFB-MYH11": "CBFB_MYH11", "PML-RARA": "PML_RARA",
          "Normal BM": "control"}

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="dinobloom_b")
ap.add_argument("--lmu_features", default="features_lmu")
ap.add_argument("--aml_features", default="features_aml")
ap.add_argument("--hovon_dir", default="data/hovon")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--nnull", type=int, default=1000)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", default="runs/concept_bridge_v2")
a = ap.parse_args()
od = os.path.join(a.out, a.backbone)
os.makedirs(od, exist_ok=True)
L = []


def say(s=""):
    print(s)
    L.append(s)


def rank_norm(X):  # average ranks: tied values get the same rank on every machine
    r = pd.DataFrame(X).rank(axis=1, method="average").to_numpy(np.float32) - 1
    return r / (X.shape[1] - 1) - 0.5


def zcols(M):
    return (M - M.mean(0)) / (M.std(0) + 1e-9)


def corr_rows(A, B):  # Pearson between each row of A and each row of B
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
    return A @ B.T / A.shape[1]


# ------------------------------------------------------------- 1. image concept detector (LMU only)
Xl = np.load(os.path.join(a.lmu_features, a.backbone, "feats.npy")).astype(np.float32)
il = pd.read_csv(os.path.join(a.lmu_features, a.backbone, "index.csv"))
c_of = {cls: c for c, (clss, _) in CONCEPTS.items() for cls in clss}
keep = il.label.isin(c_of).to_numpy()
yl = il.label[keep].map(c_of).map(CN.index).to_numpy()
sc = StandardScaler().fit(Xl[keep])
gs = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1.0]},
                  cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy", n_jobs=-1)
gs.fit(sc.transform(Xl[keep]), yl)
say(f"[{a.backbone}] LMU concept detector: {int(keep.sum())} cells, 5-fold CV balanced acc {gs.best_score_:.3f} "
    f"(C={gs.best_params_['C']}); cells per concept {np.bincount(yl, minlength=len(CN)).tolist()}")

# ------------------------------------------------------------- 2. AML-Hehr patient composition
Xa = np.load(os.path.join(a.aml_features, a.backbone, "feats.npy")).astype(np.float32)
ia = pd.read_csv(os.path.join(a.aml_features, a.backbone, "index.csv"))
P = gs.best_estimator_.predict_proba(sc.transform(Xa))
pats = ia.groupby("subject").indices
pid = sorted(pats)
comp = np.stack([P[pats[s]].mean(0) for s in pid])
plab = ia.groupby("subject").label.first().loc[pid].to_numpy()
img_prof = zcols(np.sqrt(comp))  # label-free standardisation across all patients
mean_comp = pd.DataFrame(comp, index=pid, columns=CN).groupby(plab).mean()
say("\nMean image concept share per AML-Hehr class:\n" + mean_comp.round(3).to_string())
mean_comp.round(4).to_csv(os.path.join(od, "image_composition_by_class.csv"))


# ------------------------------------------------------------- 3. gene concept scores
def load(d, name):
    e = pd.read_csv(os.path.join(d, f"{name}_expr_symbols.csv.gz"), index_col=0)
    l = pd.read_csv(os.path.join(d, f"{name}_labels.csv")).set_index("sample").subtype
    return e, l


he, hl = load(a.hovon_dir, "hovon")
me, ml = load(a.mile_dir, "mile")
genes = sorted(set(he.columns) & set(me.columns))
gi = {g: i for i, g in enumerate(genes)}
missing = [g for c in CN for g in CONCEPTS[c][1] if g not in gi]
if missing:
    say(f"\nMarker genes not on the array (dropped): {missing}")
sets = [[gi[g] for g in CONCEPTS[c][1] if g in gi] for c in CN]


def cohort(e, l, classes):
    ids = [s for s in e.index if l.get(s) in classes]
    Z = zcols(rank_norm(e.loc[ids, genes].to_numpy(np.float32)))
    return Z, np.array([l[s] for s in ids])


ZH, yH = cohort(he, hl, AML4)
ZM, yM = cohort(me, ml, ["RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA", "Normal BM"])


def gscore(Z, ss):
    return np.stack([Z[:, s].mean(1) for s in ss], 1)


def class_prof(S, y, classes):
    return zcols(np.stack([S[y == c].mean(0) for c in classes]))


# ------------------------------------------------------------- 4. evaluation helpers
rng = np.random.RandomState(0)


def zero_shot(prof_samples, y_true, prof_classes, classes):
    pred = np.array(classes)[corr_rows(prof_samples, prof_classes).argmax(1)]
    return balanced_accuracy_score(y_true, pred), pred


def boot_ci(y, pred):
    v = []
    for _ in range(a.boot):
        i = rng.randint(0, len(y), len(y))
        if len(set(y[i])) == len(set(y)):
            v.append(balanced_accuracy_score(y[i], pred[i]))
    return np.percentile(v, [2.5, 97.5])


def random_sets():
    r = np.random.RandomState(0)
    for _ in range(a.nnull):
        yield [r.choice(len(genes), len(s), replace=False) for s in sets]


def report(name, y, pred, classes, null):
    ba = balanced_accuracy_score(y, pred)
    lo, hi = boot_ci(y, pred)
    p = (1 + np.sum(np.asarray(null) >= ba)) / (len(null) + 1)
    say(f"\n{name}: balanced acc {ba:.3f} [{lo:.3f}, {hi:.3f}]  chance {1 / len(classes):.3f}  "
        f"null mean {np.mean(null):.3f} (95th pct {np.percentile(null, 95):.3f})  empirical p {p:.4f}")
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=classes), index=[f"true {c}" for c in classes], columns=classes)
    say(cm.to_string())
    store[name] = dict(null=np.asarray(null), cm=cm)
    return dict(analysis=name, bal_acc=ba, ci_lo=lo, ci_hi=hi, null_mean=np.mean(null),
                null_p95=np.percentile(null, 95), p=p)


rows, store = [], {}
img_cls4 = [IMG_OF[c] for c in AML4]
m4 = np.isin(plab, img_cls4)

# primary: gene -> image (4 AML subtypes)
SH = gscore(ZH, sets)
_, pred = zero_shot(img_prof[m4], plab[m4], class_prof(SH, yH, AML4), img_cls4)
null = [zero_shot(img_prof[m4], plab[m4], class_prof(gscore(ZH, rs), yH, AML4), img_cls4)[0] for rs in random_sets()]
rows.append(report("PRIMARY gene->image, HOVON profiles -> AML-Hehr 4 subtypes", plab[m4], pred, img_cls4, null))
say("Gene concept profile per HOVON class (z across classes):\n"
    + pd.DataFrame(class_prof(SH, yH, AML4), index=AML4, columns=CN).round(2).to_string())

# secondary: 5 classes with MILE Normal BM as control (cohort mixing caveat)
SMn = gscore(ZM, sets)[yM == "Normal BM"]
cls5 = AML4 + ["Normal BM"]
img5 = [IMG_OF[c] for c in cls5]


def prof5(ss):
    S_h = gscore(ZH, ss)
    S_n = gscore(ZM, ss)[yM == "Normal BM"]
    return zcols(np.vstack([np.stack([S_h[yH == c].mean(0) for c in AML4]), S_n.mean(0)]))


_, pred = zero_shot(img_prof, plab, prof5(sets), img5)
null = [zero_shot(img_prof, plab, prof5(rs), img5)[0] for rs in random_sets()]
rows.append(report("secondary gene->image, 5 classes (control <- MILE Normal BM)", plab, pred, img5, null))

# secondary: image -> gene (HOVON), image class profiles from labelled AML-Hehr patients
ip4 = zcols(np.stack([img_prof[plab == c].mean(0) for c in img_cls4]))
_, pred = zero_shot(SH, yH, ip4, AML4)
null = [zero_shot(gscore(ZH, rs), yH, ip4, AML4)[0] for rs in random_sets()]
rows.append(report("secondary image->gene, AML-Hehr profiles -> HOVON 4 subtypes", yH, pred, AML4, null))

# external: image -> gene on MILE (3 fusions + Normal BM)
clsM = ["RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA", "Normal BM"]
ipM = zcols(np.stack([img_prof[plab == IMG_OF[c]].mean(0) for c in clsM]))
_, pred = zero_shot(gscore(ZM, sets), yM, ipM, clsM)
null = [zero_shot(gscore(ZM, rs), yM, ipM, clsM)[0] for rs in random_sets()]
rows.append(report("external image->gene, AML-Hehr profiles -> MILE 3 fusions + Normal BM", yM, pred, clsM, null))

# ------------------------------------------------------------- 5. EXPLORATORY (not part of the pre-registered claims)
# leave-one-concept-out for the image -> gene analyses: which concepts carry the transfer?
say("\nEXPLORATORY leave-one-concept-out (image->gene balanced acc; drop = full - without concept):")
loo = []
for name, Zg, yg, cls in (("HOVON", SH, yH, AML4), ("MILE", gscore(ZM, sets), yM, clsM)):
    ip = zcols(np.stack([img_prof[plab == IMG_OF[c]].mean(0) for c in cls]))
    full = zero_shot(Zg, yg, ip, cls)[0]
    for k, c in enumerate(CN):
        keepc = [j for j in range(len(CN)) if j != k]
        ba = zero_shot(Zg[:, keepc], yg, ip[:, keepc], cls)[0]
        loo.append(dict(cohort=name, concept=c, full=full, without=ba, drop=full - ba))
loo = pd.DataFrame(loo)
say(loo.pivot(index="concept", columns="cohort", values="drop").round(3).to_string())
loo.to_csv(os.path.join(od, "exploratory_leave_one_concept_out.csv"), index=False)

pd.DataFrame(rows).to_csv(os.path.join(od, "results.csv"), index=False)
np.savez(os.path.join(od, "nulls.npz"), **{f"a{i}": store[r["analysis"]]["null"] for i, r in enumerate(rows)})
for i, r in enumerate(rows):
    store[r["analysis"]]["cm"].to_csv(os.path.join(od, f"confusion_a{i}.csv"))
open(os.path.join(od, "summary.txt"), "w").write("\n".join(L) + "\n")
print(f"\nSaved {od}/summary.txt and results.csv")
