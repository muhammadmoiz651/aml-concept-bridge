"""BeatAML external cohort, as fixed in amendment3_beataml.md.  usage: beataml_eval.py <data_dir> <image_compositions.csv> <out_dir>"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas, confusion_matrix
data, compf, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
M = {"blast": "CD34 PROM1 SPINK2 KIT", "promyelocyte": "MPO ELANE AZU1 PRTN3 CTSG", "myelocyte": "LTF CAMP LCN2 CEACAM8 MMP8",
     "neutrophil": "FCGR3B CXCR2 CSF3R FPR1 MME", "monocyte": "CD14 LYZ CSF1R FCN1 VCAN", "eosinophil": "CLC PRG2 EPX IL5RA CCR3",
     "basophil": "HDC MS4A2 CPA3 ENPP3", "lymphocyte": "CD3E CD3D CD2 MS4A1 CD79A", "erythroblast": "GYPA ALAS2 KLF1 EPB42"}
CN = list(M)
CLS = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
IMG = ["NPM1", "RUNX1_RUNX1T1", "CBFB_MYH11", "PML_RARA"]
TEXT = {0: "blast monocyte", 1: "blast myelocyte neutrophil", 2: "monocyte eosinophil", 3: "promyelocyte"}

c = pd.read_excel(f"{data}/beataml_wv1to4_clinical.xlsx")
e = pd.read_csv(f"{data}/beataml_waves1to4_norm_exp_dbgap.txt", sep="\t")
e = e[e.biotype == "protein_coding"].drop_duplicates("display_label").set_index("display_label")
e = e[[x for x in e.columns if x.startswith("BA")]]
c = c[(c.diseaseStageAtSpecimenCollection == "Initial Diagnosis")
      & c.dxAtSpecimenAcquisition.astype(str).str.startswith("ACUTE MYELOID") & c.dbgap_rnaseq_sample.isin(e.columns)].copy()
c["pref"] = c.specimenType.map({"Bone Marrow Aspirate": 0, "Peripheral Blood": 1, "Leukapheresis": 2})
c = c.sort_values(["pref", "dbgap_rnaseq_sample"]).drop_duplicates("dbgap_subject_id")
c["y"] = np.where(c.consensusAMLFusions.isin(CLS[1:]), c.consensusAMLFusions, np.where(c.NPM1 == "positive", "NPM1", ""))
c = c[c.y != ""]
y = c.y.to_numpy(); genes = e.index.to_numpy(); gi = {g: i for i, g in enumerate(genes)}
X = e[c.dbgap_rnaseq_sample].to_numpy(np.float32).T
assert not np.isnan(X).any()
rank = (pd.DataFrame(X).rank(axis=1).to_numpy(np.float32) - 1) / (X.shape[1] - 1) - 0.5
z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
Z = z(rank)
sets = [[gi[g] for g in M[k].split() if g in gi] for k in CN]
print("genes", len(genes), "| patients", pd.Series(y).value_counts().to_dict(),
      "| specimens", c.specimenType.value_counts().to_dict(),
      "| missing markers", [g for k in CN for g in M[k].split() if g not in gi])

def corr(A, B):
    A = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-9)
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-9)
    return A @ B.T / A.shape[1]
score = lambda ss: np.stack([Z[:, s].mean(1) for s in ss], 1)
cprof = lambda S, lab, cl: z(np.stack([S[lab == k].mean(0) for k in cl]))
pred = lambda S, P, cl: np.array(cl)[corr(S, P).argmax(1)]
def boot(t, p):
    r = np.random.RandomState(0); v = []
    for _ in range(2000):
        i = r.randint(0, len(t), len(t))
        if len(set(t[i])) == len(set(t)): v.append(bas(t[i], p[i]))
    return np.percentile(v, [2.5, 97.5])
r = np.random.RandomState(0)
rand = [[r.choice(len(genes), len(s), replace=False) for s in sets] for _ in range(1000)]
# expression-matched genes: same bin of mean rank (20) and spread (5)
mb = pd.qcut(rank.mean(0).astype(float), 20, labels=False, duplicates="drop")
sb = pd.qcut(rank.std(0).astype(float), 5, labels=False, duplicates="drop")
marker = {i for s in sets for i in s}
pool = {}
for i in range(len(genes)):
    if i not in marker: pool.setdefault((mb[i], sb[i]), []).append(i)
r = np.random.RandomState(1)
matched = [[[r.choice(pool[(mb[i], sb[i])]) for i in s] for s in sets] for _ in range(1000)]
r = np.random.RandomState(2)
perms = [r.permutation(len(CN)) for _ in range(10000)]
S = score(sets)
text = z(np.array([[1.0 if k in TEXT[j].split() else 0.0 for k in CN] for j in range(4)]))
p_of = lambda obs, null: (1 + np.sum(np.asarray(null) >= obs)) / (1 + len(null))
comp = pd.read_csv(compf)
rows = []
def add(name, enc, t, p, null):
    ba = bas(t, p); lo, hi = boot(t, p)
    rows.append(dict(analysis=name, encoder=enc, n=len(t), bal_acc=ba, ci_lo=lo, ci_hi=hi,
                     null_mean=np.mean(null), null_p95=np.percentile(null, 95), p=p_of(ba, null)))
    return ba
for enc in ["dinobloom_b", "dinov2_b"]:
    d = comp[comp.backbone == enc].sort_values("patient")
    ip = z(np.sqrt(d[CN].to_numpy(float))); lab = d.label.to_numpy()
    img = cprof(ip, lab, IMG)
    pr = pred(S, img, CLS)
    ba = add("image->gene", enc, y, pr, [bas(y, pred(score(q), img, CLS)) for q in rand])
    pd.DataFrame(confusion_matrix(y, pr, labels=CLS), CLS, CLS).to_csv(f"{od}/confusion_{enc}.csv")
    rows[-1]["p_permuted_concepts"] = p_of(ba, [bas(y, pred(S[:, q], img, CLS)) for q in perms])
    rows[-1]["p_matched_genes"] = p_of(ba, [bas(y, pred(score(q), img, CLS)) for q in matched])
    for sp, nm in [("Bone Marrow Aspirate", "image->gene, marrow only"), ("Peripheral Blood", "image->gene, blood only")]:
        m = (c.specimenType == sp).to_numpy()
        if len(set(y[m])) == 4:
            add(nm, enc, y[m], pr[m], [bas(y[m], pred(score(q), img, CLS)[m]) for q in rand])
    mi = np.isin(lab, IMG); t = lab[mi]
    add("gene->image", enc, t, pred(ip[mi], cprof(S, y, CLS), IMG),
        [bas(t, pred(ip[mi], cprof(score(q), y, CLS), IMG)) for q in rand])
pt = pred(S, text, CLS)
add("textbook profiles", "none", y, pt, [bas(y, pred(score(q), text, CLS)) for q in rand])
res = pd.DataFrame(rows)
sec = res.index[((res.analysis == "image->gene") & (res.encoder == "dinov2_b")) | (res.analysis == "gene->image")]
last = 0
for k, i in enumerate(res.loc[sec].sort_values("p").index):
    last = max(last, min(1, res.p[i] * (len(sec) - k))); res.loc[i, "p_holm"] = last
res.to_csv(f"{od}/beataml_results.csv", index=False)
print(res.round(4).to_string(index=False))
