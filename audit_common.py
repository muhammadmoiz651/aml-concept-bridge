"""Shared helpers for the Tier A audit (amendment 4). Exploratory, nothing here changes the pre-specified analyses."""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import precision_recall_fscore_support

CONCEPTS = {  # concept: (LMU classes, marker genes), identical to concept_bridge_v2.py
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
MARKERS = [g for c in CN for g in CONCEPTS[c][1]]  # 42 genes, concept order
COLSETS = []
_k = 0
for _c in CN:
    COLSETS.append(list(range(_k, _k + len(CONCEPTS[_c][1]))))
    _k += len(CONCEPTS[_c][1])
TEXTBOOK = {  # written after the first image results were known (see Methods 3.5)
    "NPM1": ["blast", "monocyte"],
    "RUNX1-RUNX1T1": ["blast", "myelocyte", "neutrophil"],
    "CBFB-MYH11": ["monocyte", "eosinophil"],
    "PML-RARA": ["promyelocyte"],
    "Normal BM": ["neutrophil", "myelocyte", "lymphocyte", "erythroblast"],
}
IMG_OF = {"NPM1": "NPM1", "RUNX1-RUNX1T1": "RUNX1_RUNX1T1", "CBFB-MYH11": "CBFB_MYH11",
          "PML-RARA": "PML_RARA", "Normal BM": "control"}
FUS = ["RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]


def zcols(M):
    return (M - M.mean(0)) / (M.std(0) + 1e-9)


def corr_rows(A, B):
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
    return A @ B.T / A.shape[1]


def rank_norm(X):  # average ranks, identical to concept_bridge_v2.py
    r = pd.DataFrame(X).rank(axis=1, method="average").to_numpy(np.float32) - 1
    return r / (X.shape[1] - 1) - 0.5


def fast_bas(yi, pi, K):
    cm = np.bincount(yi * K + pi, minlength=K * K).reshape(K, K)
    sup = cm.sum(1)
    ok = sup > 0
    return float((np.diag(cm)[ok] / sup[ok]).mean())


def concept_scores(Z, colsets=COLSETS):
    return np.stack([Z[:, s].mean(1) for s in colsets], 1)


def textbook_profile(classes):
    return zcols(np.array([[1.0 if c in TEXTBOOK[k] else 0.0 for c in CN] for k in classes]))


def image_profiles(comp, plab, classes, hard=False):
    """Label-free z-scoring over all patients, then class means from labelled AML-Hehr patients."""
    ip = zcols(np.sqrt(comp))
    prof = zcols(np.stack([ip[plab == IMG_OF[c]].mean(0) for c in classes]))
    return prof, ip


def assign(S, prof, classes):
    C = corr_rows(S, prof)
    return C, np.array(classes)[C.argmax(1)]


def metrics(y, pred, classes):
    yi = np.array([classes.index(v) for v in y])
    pi = np.array([classes.index(v) for v in pred])
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    per = pd.DataFrame(dict(cls=classes, support=s, n_predicted=[int((pred == c).sum()) for c in classes],
                            precision=p, recall=r, f1=f))
    tot = dict(n=len(y), chance=1 / len(classes), bal_acc=fast_bas(yi, pi, len(classes)),
               accuracy=float((y == pred).mean()), macro_f1=float(f.mean()))
    return tot, per


def boot_ci(y, pred, classes, B=2000, seed=0):
    K = len(classes)
    yi = np.array([classes.index(v) for v in y]); pi = np.array([classes.index(v) for v in pred])
    r = np.random.RandomState(seed); v = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if len(set(yi[i])) == K:
            v.append(fast_bas(yi[i], pi[i], K))
    return np.percentile(v, [2.5, 97.5])


def paired_boot(y, p1, p2, classes, B=2000, seed=0):
    """BA(p1) - BA(p2) with patient resampling; same resample for both."""
    K = len(classes)
    yi = np.array([classes.index(v) for v in y])
    a = np.array([classes.index(v) for v in p1]); b = np.array([classes.index(v) for v in p2])
    r = np.random.RandomState(seed); v = []
    for _ in range(B):
        i = r.randint(0, len(y), len(y))
        if len(set(yi[i])) == K:
            v.append(fast_bas(yi[i], a[i], K) - fast_bas(yi[i], b[i], K))
    d = fast_bas(yi, a, K) - fast_bas(yi, b, K)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return d, lo, hi


def label_perm_null(y, pred, classes, n=1000, seed=0):
    """Null: predictions are independent of the target labels (frozen scores, labels shuffled)."""
    K = len(classes)
    yi = np.array([classes.index(v) for v in y]); pi = np.array([classes.index(v) for v in pred])
    obs = fast_bas(yi, pi, K)
    r = np.random.RandomState(seed)
    null = np.array([fast_bas(r.permutation(yi), pi, K) for _ in range(n)])
    return obs, null, (1 + np.sum(null >= obs)) / (n + 1), int(np.sum(null >= obs))


def mapping_enumeration(S, y, prof, classes):
    """All K! ways of attaching the class profiles to class names; rank of the true mapping."""
    K = len(classes)
    yi = np.array([classes.index(v) for v in y])
    pidx = corr_rows(S, prof).argmax(1)
    vals = {}
    for perm in permutations(range(K)):
        vals[perm] = fast_bas(yi, np.array(perm)[pidx], K)
    obs = vals[tuple(range(K))]
    better = sum(v > obs + 1e-12 for v in vals.values())
    return obs, 1 + better, len(vals)


def random_profile_null(S, y, classes, n=1000, seed=0):
    K = len(classes)
    yi = np.array([classes.index(v) for v in y])
    r = np.random.RandomState(seed); v = []
    for _ in range(n):
        prof = zcols(r.randn(K, S.shape[1]))
        v.append(fast_bas(yi, corr_rows(S, prof).argmax(1), K))
    return np.array(v)


def prior_assignment(C, prior):
    """Balanced assignment: class sizes follow a prior taken from the SOURCE (or uniform), never target labels."""
    n, K = C.shape
    raw = np.asarray(prior, float) / np.sum(prior) * n
    cap = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - cap))[: n - cap.sum()]:
        cap[j] += 1
    cols = np.repeat(np.arange(K), cap)
    rr, cc = linear_sum_assignment(-C[:, cols])
    out = np.empty(n, int); out[rr] = cols[cc]
    return out


def full_pipeline_boot(comp, plab, Rm, y, classes, B=2000, seed=0):
    """Image->gene bootstrap that redraws source patients (all AML-Hehr classes, stratified) AND target samples
    (stratified by class) and recomputes every transform: image z-scoring, class profiles, target gene z-scoring."""
    K = len(classes)
    r = np.random.RandomState(seed)
    src = [np.where(plab == u)[0] for u in np.unique(plab)]
    tgt = [np.where(y == c)[0] for c in classes]
    v = []
    for _ in range(B):
        si = np.concatenate([r.choice(g, len(g)) for g in src])
        ti = np.concatenate([r.choice(g, len(g)) for g in tgt])
        ip = zcols(np.sqrt(comp[si])); pl = plab[si]
        prof = zcols(np.stack([ip[pl == IMG_OF[c]].mean(0) for c in classes]))
        S = concept_scores(zcols(Rm[ti]))
        yi = np.concatenate([np.full(len(g), k) for k, g in enumerate(tgt)])
        v.append(fast_bas(yi, corr_rows(S, prof).argmax(1), K))
    return np.percentile(v, [2.5, 97.5])


def marker_leave_one_out(Z, y, prof, classes):
    K = len(classes)
    yi = np.array([classes.index(v) for v in y])
    full = fast_bas(yi, corr_rows(concept_scores(Z), prof).argmax(1), K)
    rows = []
    for j, g in enumerate(MARKERS):
        cs = [[c for c in s if c != j] for s in COLSETS]
        rows.append(dict(marker=g, bal_acc=fast_bas(yi, corr_rows(concept_scores(Z, cs), prof).argmax(1), K)))
    d = pd.DataFrame(rows); d["delta_vs_full"] = full - d.bal_acc
    return full, d


def concept_leave_out(S, y, prof, classes, B=2000, seed=0):
    """Delta BA = full - without concept (negative = removal helps), paired bootstrap CI."""
    K = len(classes)
    yi = np.array([classes.index(v) for v in y])
    pf = corr_rows(S, prof).argmax(1)
    r = np.random.RandomState(seed)
    idx = [r.randint(0, len(y), len(y)) for _ in range(B)]
    idx = [i for i in idx if len(set(yi[i])) == K]
    rows = []
    for k, c in enumerate(CN):
        keep = [j for j in range(len(CN)) if j != k]
        pw = corr_rows(S[:, keep], prof[:, keep]).argmax(1)
        d = fast_bas(yi, pf, K) - fast_bas(yi, pw, K)
        v = [fast_bas(yi[i], pf[i], K) - fast_bas(yi[i], pw[i], K) for i in idx]
        rows.append(dict(concept=c, delta_ba=d, ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5)))
    return pd.DataFrame(rows)


def case_table(ids, y, pred, C, classes):
    d = pd.DataFrame(C, columns=[f"r_{c}" for c in classes])
    s = np.sort(C, 1)
    d.insert(0, "margin_top2", s[:, -1] - s[:, -2])
    d.insert(0, "pred", pred); d.insert(0, "true", y); d.insert(0, "id", ids)
    return d
