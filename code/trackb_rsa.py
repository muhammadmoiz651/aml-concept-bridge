"""
trackb_rsa.py - Track B: do genetic AML subtypes that look alike in blood smears also look alike in
gene expression? Representational similarity analysis (RSA) without training and without pairing.

Image side : frozen cell features of AML-Hehr; patient = mean standardised cell feature; class = mean of
             its patients; cosine distance between centred class means.
Gene side  : rank-normalised microarray samples (shared genes, top-N variance), class means, cosine distance.
Configs    : mile4  control/t(8;21)/t(15;17)/inv(16) from MILE (24 relabellings, min p 0.042)
             hovon4 t(8;21)/t(15;17)/inv(16)/NPM1 from HOVON GSE14468 - independent cohort, adds NPM1
             mix5   Normal BM (MILE) + the 4 HOVON AML classes (120 relabellings, min p 0.008);
                    caveat: control and AML come from different gene cohorts
Statistic  : Spearman / Pearson of the pairwise distances; exact permutation p; bootstrap 95% CI;
             wrong-disease control (MILE B-ALL / T-ALL classes in the same slots); MILE-vs-HOVON
             replication of the 3 shared fusion distances.

  python code\\trackb_rsa.py --backbones dinobloom_b dinov2_b resnet50
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# each config: list of (image class, gene cohort, gene label)
CONFIGS = {
    "mile4": [("control", "mile", "Normal BM"), ("RUNX1_RUNX1T1", "mile", "RUNX1-RUNX1T1"),
              ("PML_RARA", "mile", "PML-RARA"), ("CBFB_MYH11", "mile", "CBFB-MYH11")],
    "hovon4": [("RUNX1_RUNX1T1", "hovon", "RUNX1-RUNX1T1"), ("PML_RARA", "hovon", "PML-RARA"),
               ("CBFB_MYH11", "hovon", "CBFB-MYH11"), ("NPM1", "hovon", "NPM1")],
    "mix5": [("control", "mile", "Normal BM"), ("RUNX1_RUNX1T1", "hovon", "RUNX1-RUNX1T1"),
             ("PML_RARA", "hovon", "PML-RARA"), ("CBFB_MYH11", "hovon", "CBFB-MYH11"), ("NPM1", "hovon", "NPM1")],
}
WRONG = ["ETV6-RUNX1", "TCF3-PBX1", "BCR-ABL1", "Other B-ALL", "T-ALL"]  # MILE, wrong disease

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["dinobloom_b", "dinov2_b", "resnet50"])
ap.add_argument("--features", default="features_aml")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--hovon_dir", default="data/hovon")
ap.add_argument("--configs", nargs="+", default=["mile4", "hovon4", "mix5"])
ap.add_argument("--ngenes", type=int, default=2000)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", default="runs/trackb_rsa")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def cosdist(C):
    C = C - C.mean(0, keepdims=True)
    C = C / np.linalg.norm(C, axis=1, keepdims=True)
    return 1 - C @ C.T


def rank_norm(X):
    r = X.argsort(1).argsort(1).astype(np.float32)
    return r / (X.shape[1] - 1) - 0.5


# ------------------------------------------------------------------ gene side
def load_cohort(d, name):
    f = os.path.join(d, f"{name}_expr_symbols.csv.gz")
    if not os.path.exists(f):
        return None
    e = pd.read_csv(f, index_col=0)
    l = pd.read_csv(os.path.join(d, f"{name}_labels.csv")).set_index("sample").subtype
    return e, l


cohorts = {"mile": load_cohort(a.mile_dir, "mile"), "hovon": load_cohort(a.hovon_dir, "hovon")}
cohorts = {k: v for k, v in cohorts.items() if v is not None}
common = sorted(set.intersection(*[set(e.columns) for e, _ in cohorts.values()]))
print("Gene cohorts:", {k: len(v[0]) for k, v in cohorts.items()}, f"| shared genes {len(common)}")


def gene_block(spec):
    """Rank-normalised samples of the requested (cohort, label) classes on shared genes."""
    Xs, ys = [], []
    for _, coh, glab in spec:
        e, l = cohorts[coh]
        ids = [s for s in e.index if l.get(s) == glab]
        Xs.append(rank_norm(e.loc[ids, common].to_numpy(np.float32)))
        ys += [f"{coh}:{glab}"] * len(ids)
    X = np.vstack(Xs)
    y = np.array(ys)
    sel = np.argsort(X.var(0))[::-1][:a.ngenes]
    return X[:, sel], y, sel


def corr(Di, Dg_, iu):
    x, y = Di[iu], Dg_[iu]
    return spearmanr(x, y)[0], pearsonr(x, y)[0]


def perm_p(Di, Dg_, iu, stat_idx):
    k = len(Di)
    obs = corr(Di, Dg_, iu)[stat_idx]
    null = [corr(Di, Dg_[np.ix_(p, p)], iu)[stat_idx] for p in itertools.permutations(range(k))]
    return float(np.mean(np.array(null) >= obs - 1e-12)), len(null)


feats = {}
for bb in a.backbones:
    X = np.load(os.path.join(a.features, bb, "feats.npy")).astype(np.float32)
    idx = pd.read_csv(os.path.join(a.features, bb, "index.csv"))
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    pats = idx.groupby("subject").indices
    plab = idx.groupby("subject").label.first()
    feats[bb] = ({s: X[ix].mean(0) for s, ix in pats.items()}, plab)

lines = [f"RSA: morphology (AML-Hehr) vs transcriptome distances, {a.ngenes} genes, cosine distance of centred class means",
         "p = exact permutation over all relabellings of the gene classes; CI = bootstrap over patients and samples\n"]
for cfg in a.configs:
    spec = CONFIGS[cfg]
    if any(coh not in cohorts for _, coh, _ in spec):
        lines.append(f"[{cfg}] skipped: cohort missing")
        continue
    img_classes = [c for c, _, _ in spec]
    k = len(spec)
    iu = np.triu_indices(k, 1)
    GX, gy, sel = gene_block(spec)
    gkeys = [f"{coh}:{g}" for _, coh, g in spec]
    gidx = {g: np.where(gy == g)[0] for g in gkeys}

    def gene_dist(rng=None):
        cents = []
        for g in gkeys:
            ix = gidx[g]
            if rng is not None:
                ix = rng.choice(ix, len(ix), replace=True)
            cents.append(GX[ix].mean(0))
        return cosdist(np.stack(cents))

    Dg = gene_dist()
    # wrong-disease control: MILE B-ALL / T-ALL classes in the same slots
    wrong_ok = "mile" in cohorts and k <= len(WRONG)
    if wrong_ok:
        e, l = cohorts["mile"]
        wc = []
        for wlab in WRONG[:k]:
            ids = [s for s in e.index if l.get(s) == wlab]
            wc.append(rank_norm(e.loc[ids, common].to_numpy(np.float32))[:, sel].mean(0))
        Dw = cosdist(np.stack(wc))
    pd.DataFrame(Dg, index=img_classes, columns=img_classes).round(3).to_csv(os.path.join(a.out, f"gene_distances_{cfg}.csv"))
    lines.append(f"[{cfg}] classes: " + ", ".join(f"{c}<->{g}" for c, g in zip(img_classes, gkeys)))
    lines.append("   gene samples: " + ", ".join(f"{g.split(':')[1]} {len(gidx[g])}" for g in gkeys))
    for bb in a.backbones:
        pmean, plab = feats[bb]
        cls_pats = {c: [s for s in pmean if plab[s] == c] for c in img_classes}

        def img_dist(rng=None):
            cents = []
            for c in img_classes:
                ps = cls_pats[c]
                if rng is not None:
                    ps = list(rng.choice(ps, len(ps), replace=True))
                cents.append(np.mean([pmean[s] for s in ps], 0))
            return cosdist(np.stack(cents))

        Di = img_dist()
        pd.DataFrame(Di, index=img_classes, columns=img_classes).round(3).to_csv(
            os.path.join(a.out, f"image_distances_{cfg}_{bb}.csv"))
        rs, rp = corr(Di, Dg, iu)
        (ps, nperm), (pp, _) = perm_p(Di, Dg, iu, 0), perm_p(Di, Dg, iu, 1)
        rng = np.random.RandomState(0)
        boots = np.array([corr(img_dist(rng), gene_dist(rng), iu) for _ in range(a.boot)])
        lo_s, hi_s = np.nanpercentile(boots[:, 0], [2.5, 97.5])
        lo_p, hi_p = np.nanpercentile(boots[:, 1], [2.5, 97.5])
        txt = (f"   {bb:<12} Spearman {rs:+.2f} [{lo_s:+.2f},{hi_s:+.2f}] p={ps:.3f}   "
               f"Pearson {rp:+.2f} [{lo_p:+.2f},{hi_p:+.2f}] p={pp:.3f}   (perms {nperm}, min p {1 / nperm:.3f})")
        if wrong_ok:
            ws, wp = corr(Di, Dw, iu)
            txt += f"   wrong-disease Spearman {ws:+.2f}"
        lines.append(txt)
    order = np.argsort(Dg[iu])
    lines.append("   gene closest -> farthest: " + ", ".join(f"{img_classes[iu[0][j]]}-{img_classes[iu[1][j]]}" for j in order))
    Di0 = cosdist(np.stack([np.mean([feats[a.backbones[0]][0][s] for s in feats[a.backbones[0]][0]
                                     if feats[a.backbones[0]][1][s] == c], 0) for c in img_classes]))
    order = np.argsort(Di0[iu])
    lines.append(f"   image ({a.backbones[0]}) closest -> farthest: " + ", ".join(
        f"{img_classes[iu[0][j]]}-{img_classes[iu[1][j]]}" for j in order) + "\n")

# gene-side replication: MILE vs HOVON on the three shared fusion subtypes
if {"mile", "hovon"} <= set(cohorts):
    shared = ["RUNX1-RUNX1T1", "PML-RARA", "CBFB-MYH11"]
    D = {}
    for coh in ("mile", "hovon"):
        spec = [(g, coh, g) for g in shared]
        GX, gy, _ = gene_block(spec)
        D[coh] = cosdist(np.stack([GX[gy == f"{coh}:{g}"].mean(0) for g in shared]))
    iu3 = np.triu_indices(3, 1)
    lines.append("Gene-side replication (3 fusions, 3 distances): MILE " +
                 ", ".join(f"{v:.2f}" for v in D["mile"][iu3]) + " | HOVON " +
                 ", ".join(f"{v:.2f}" for v in D["hovon"][iu3]) +
                 f"  (pairs {', '.join(f'{shared[i][:5]}-{shared[j][:5]}' for i, j in zip(*iu3))})")

rep = "\n".join(lines)
open(os.path.join(a.out, "rsa_summary.txt"), "w").write(rep + "\n")
print(rep)
