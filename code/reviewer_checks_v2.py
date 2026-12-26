"""
reviewer_checks.py - extra EXPLORATORY checks for the image->gene result (not part of the pre-specified plan).
Run from the project folder, after concept_bridge.py:

  python code\\reviewer_checks.py --backbone dinobloom_b
  python code\\reviewer_checks.py --backbone dinov2_b

1. Concept-permutation null : same marker sets, but matched to the WRONG image concepts.
2. Expression-matched null  : random genes with similar mean and spread as each marker (harder than any random gene).
3. Textbook baseline        : hand-written class profiles, no images at all.
4. Fusion classes only      : 3 classes (chance 0.333), comparable with the supervised MLP on MILE.
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

CONCEPTS = {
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
# Written from general haematology, fixed BEFORE running. Do not edit after seeing results.
TEXTBOOK = {
    "NPM1": ["blast", "monocyte"],
    "RUNX1-RUNX1T1": ["blast", "myelocyte", "neutrophil"],
    "CBFB-MYH11": ["monocyte", "eosinophil"],
    "PML-RARA": ["promyelocyte"],
    "Normal BM": ["neutrophil", "myelocyte", "lymphocyte", "erythroblast"],
}
IMG_OF = {"NPM1": "NPM1", "RUNX1-RUNX1T1": "RUNX1_RUNX1T1", "CBFB-MYH11": "CBFB_MYH11",
          "PML-RARA": "PML_RARA", "Normal BM": "control"}
FUS = ["RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="dinobloom_b")
ap.add_argument("--lmu_features", default="features_lmu")
ap.add_argument("--aml_features", default="features_aml")
ap.add_argument("--hovon_dir", default="data/hovon")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--nnull", type=int, default=1000)
ap.add_argument("--nperm", type=int, default=10000)
ap.add_argument("--out", default="runs/reviewer_checks_v2")
a = ap.parse_args()
od = os.path.join(a.out, a.backbone)
os.makedirs(od, exist_ok=True)

def zcols(M): return (M - M.mean(0)) / (M.std(0) + 1e-9)
def corr(A, B):
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
    return A @ B.T / A.shape[1]
def score(S, y, prof, classes): return bacc(y, np.array(classes)[corr(S, prof).argmax(1)])
def pval(null, obs): return (1 + np.sum(np.asarray(null) >= obs)) / (len(null) + 1)

# image side (identical to concept_bridge.py)
Xl = np.load(os.path.join(a.lmu_features, a.backbone, "feats.npy")).astype(np.float32)
il = pd.read_csv(os.path.join(a.lmu_features, a.backbone, "index.csv"))
c_of = {k: c for c, (ks, _) in CONCEPTS.items() for k in ks}
keep = il.label.isin(c_of).to_numpy()
yl = il.label[keep].map(c_of).map(CN.index).to_numpy()
sc = StandardScaler().fit(Xl[keep])
gs = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1.0]},
                  cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy", n_jobs=-1)
gs.fit(sc.transform(Xl[keep]), yl)
Xa = np.load(os.path.join(a.aml_features, a.backbone, "feats.npy")).astype(np.float32)
ia = pd.read_csv(os.path.join(a.aml_features, a.backbone, "index.csv"))
P = gs.best_estimator_.predict_proba(sc.transform(Xa))
pats = ia.groupby("subject").indices
pid = sorted(pats)
img = zcols(np.sqrt(np.stack([P[pats[s]].mean(0) for s in pid])))
plab = ia.groupby("subject").label.first().loc[pid].to_numpy()

# gene side
def load(d, n):
    e = pd.read_csv(os.path.join(d, f"{n}_expr_symbols.csv.gz"), index_col=0)
    l = pd.read_csv(os.path.join(d, f"{n}_labels.csv")).set_index("sample").subtype
    return e, l
he, hl = load(a.hovon_dir, "hovon")
me, ml = load(a.mile_dir, "mile")
genes = sorted(set(he.columns) & set(me.columns))
gi = {g: i for i, g in enumerate(genes)}
sets = [[gi[g] for g in CONCEPTS[c][1] if g in gi] for c in CN]
markers = {i for s in sets for i in s}

def cohort(e, l, classes):
    ids = [s for s in e.index if l.get(s) in classes]
    X = e.loc[ids, genes].to_numpy(np.float32)
    R = (pd.DataFrame(X).rank(axis=1, method="average").to_numpy(np.float32) - 1) / (X.shape[1] - 1) - 0.5
    return zcols(R), np.array([l[s] for s in ids]), R.mean(0), R.std(0)

def gscore(Z, ss): return np.stack([Z[:, s].mean(1) for s in ss], 1)

def matched_bins(mean, std):
    order = lambda v: v.argsort().argsort()
    mb = order(mean) * 20 // len(mean)
    sb = np.zeros(len(mean), int)
    for b in range(20):
        idx = np.where(mb == b)[0]
        sb[idx] = order(std[idx]) * 5 // max(len(idx), 1)
    key = mb * 5 + sb
    pool = {k: np.array([i for i in np.where(key == k)[0] if i not in markers]) for k in np.unique(key)}
    return key, pool

rows = []
for name, e, l, classes in (
        ("HOVON 4 classes", he, hl, ["NPM1"] + FUS),
        ("MILE 3 fusions + Normal BM", me, ml, FUS + ["Normal BM"]),
        ("HOVON fusions only", he, hl, FUS),
        ("MILE fusions only", me, ml, FUS)):
    Z, y, mean, std = cohort(e, l, classes)
    S = gscore(Z, sets)
    prof = zcols(np.stack([img[plab == IMG_OF[c]].mean(0) for c in classes]))
    obs = score(S, y, prof, classes)
    r = np.random.RandomState(0)
    perm = []
    for _ in range(a.nperm):
        perm.append(score(S[:, r.permutation(len(CN))], y, prof, classes))
    key, pool = matched_bins(mean, std)
    r = np.random.RandomState(0)
    matched = []
    for _ in range(a.nnull):
        rs = [[r.choice(pool[key[g]]) for g in s] for s in sets]
        matched.append(score(gscore(Z, rs), y, prof, classes))
    tb = zcols(np.array([[1.0 if c in TEXTBOOK[k] else 0.0 for c in CN] for k in classes]))
    rows.append(dict(analysis=name, chance=1 / len(classes), image_profiles=obs,
                     p_permuted_concepts=pval(perm, obs), permuted_95th=np.percentile(perm, 95),
                     p_matched_genes=pval(matched, obs), matched_95th=np.percentile(matched, 95),
                     textbook_no_images=score(S, y, tb, classes)))
    print(f"done: {name}")

t = pd.DataFrame(rows)
txt = f"[{a.backbone}] EXPLORATORY reviewer checks\n\n" + t.set_index("analysis").T.round(4).to_string() + "\n"
print(txt)
t.to_csv(os.path.join(od, "checks.csv"), index=False)
open(os.path.join(od, "summary.txt"), "w").write(txt)
