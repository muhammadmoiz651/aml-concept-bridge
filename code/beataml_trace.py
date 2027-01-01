"""Trace file for the BeatAML analyses of Table 7 (added in v9, 1 January 2027).

It repeats beataml_eval.py step by step, with the same seeds, the same order of random draws and the same
functions, and additionally writes what beataml_eval.py computes but does not save:
  * case-level predictions for the gene->image direction (per image) and for the textbook profiles (per patient);
  * the textbook confusion matrix;
  * every null vector (random gene sets, expression-matched genes, permuted concepts) and every bootstrap
    vector, one balanced accuracy per draw, in draw order;
  * the exceedance count k behind every p, with p = (1 + k) / (N + 1).
At the end it checks that every value it recomputes equals outputs/original_results/beataml_results.csv.

usage: beataml_trace.py <beataml_data_dir> <image_compositions.csv> <out_dir> [<beataml_results.csv to check>]
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as bas, confusion_matrix, f1_score

data, compf, od = sys.argv[1:4]; check = sys.argv[4] if len(sys.argv) > 4 else None
os.makedirs(od, exist_ok=True)
# ---- identical to beataml_eval.py from here to the end of the null definitions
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
rank = (pd.DataFrame(X).rank(axis=1).to_numpy(np.float32) - 1) / (X.shape[1] - 1) - 0.5
z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
Z = z(rank)
sets = [[gi[g] for g in M[k].split() if g in gi] for k in CN]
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
    return np.asarray(v)
r = np.random.RandomState(0)
rand = [[r.choice(len(genes), len(s), replace=False) for s in sets] for _ in range(1000)]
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
comp = pd.read_csv(compf)
# ---- tracing
nulls, boots, ledger, res = [], [], [], []
def keep(name, enc, kind, vec, obs):
    vec = np.asarray(vec, float)
    nulls.append(pd.DataFrame(dict(analysis=name, encoder=enc, null=kind, draw=np.arange(1, len(vec) + 1), bal_acc=vec)))
    k = int(np.sum(vec >= obs)); p = (1 + k) / (1 + len(vec))
    ledger.append(dict(analysis=name, encoder=enc, null=kind, draws=len(vec), exceedances=k, p=p))
    return p
def add(name, enc, t, p, null):
    ba = bas(t, p); bv = boot(t, p)
    boots.append(pd.DataFrame(dict(analysis=name, encoder=enc, draw=np.arange(1, len(bv) + 1), bal_acc=bv)))
    pv = keep(name, enc, "random_gene_sets", null, ba)
    res.append(dict(analysis=name, encoder=enc, n=len(t), bal_acc=ba, ci_lo=np.percentile(bv, 2.5), ci_hi=np.percentile(bv, 97.5),
                    null_mean=np.mean(null), null_p95=np.percentile(null, 95), p=pv))
    return ba
ids = c.dbgap_rnaseq_sample.to_numpy()
for enc in ["dinobloom_b", "dinov2_b"]:
    d = comp[comp.backbone == enc].sort_values("patient")
    ip = z(np.sqrt(d[CN].to_numpy(float))); lab = d.label.to_numpy()
    img = cprof(ip, lab, IMG)
    pr = pred(S, img, CLS)
    ba = add("image->gene", enc, y, pr, [bas(y, pred(score(q), img, CLS)) for q in rand])
    res[-1]["p_permuted_concepts"] = keep("image->gene", enc, "permuted_concepts", [bas(y, pred(S[:, q], img, CLS)) for q in perms], ba)
    res[-1]["p_matched_genes"] = keep("image->gene", enc, "expression_matched_genes", [bas(y, pred(score(q), img, CLS)) for q in matched], ba)
    for sp, nm in [("Bone Marrow Aspirate", "image->gene, marrow only"), ("Peripheral Blood", "image->gene, blood only")]:
        m = (c.specimenType == sp).to_numpy()
        if len(set(y[m])) == 4:
            add(nm, enc, y[m], pr[m], [bas(y[m], pred(score(q), img, CLS)[m]) for q in rand])
    mi = np.isin(lab, IMG); t = lab[mi]
    pg = pred(ip[mi], cprof(S, y, CLS), IMG)
    add("gene->image", enc, t, pg, [bas(t, pred(ip[mi], cprof(score(q), y, CLS), IMG)) for q in rand])
    Cg = corr(ip[mi], cprof(S, y, CLS))
    cl = pd.DataFrame(Cg, columns=[f"corr_{k}" for k in IMG]); cl.insert(0, "predicted", pg); cl.insert(0, "true", t)
    cl.insert(0, "image_patient", d.patient.to_numpy()[mi]); cl.to_csv(f"{od}/case_level_gene2img_{enc}_BeatAML.csv", index=False)
pt = pred(S, text, CLS)
add("textbook profiles", "none", y, pt, [bas(y, pred(score(q), text, CLS)) for q in rand])
Ct = corr(S, text)
cl = pd.DataFrame(Ct, columns=[f"corr_{k}" for k in CLS]); cl.insert(0, "predicted", pt); cl.insert(0, "true", y)
cl.insert(0, "specimen_type", c.specimenType.to_numpy()); cl.insert(0, "dbgap_rnaseq_sample", ids)
cl.to_csv(f"{od}/case_level_textbook_BeatAML.csv", index=False)
pd.DataFrame(confusion_matrix(y, pt, labels=CLS), CLS, CLS).to_csv(f"{od}/confusion_textbook_BeatAML4.csv")
pd.concat(nulls).to_csv(f"{od}/null_vectors_BeatAML.csv.gz", index=False)
pd.concat(boots).to_csv(f"{od}/bootstrap_vectors_BeatAML.csv.gz", index=False)
pd.DataFrame(ledger).to_csv(f"{od}/exceedance_counts_BeatAML.csv", index=False)
out = pd.DataFrame(res); out.to_csv(f"{od}/beataml_results_traced.csv", index=False)
print(out.round(4).to_string(index=False))
print("textbook: accuracy", round((pt == y).mean(), 6), "macro-F1", round(f1_score(y, pt, labels=CLS, average="macro"), 6))
if check:
    ref = pd.read_csv(check)
    cols = ["n", "bal_acc", "ci_lo", "ci_hi", "null_mean", "null_p95", "p", "p_permuted_concepts", "p_matched_genes"]
    m = ref.merge(out, on=["analysis", "encoder"], suffixes=("_ref", ""))
    bad = [(a, e_, k, m.loc[i, k + "_ref"], m.loc[i, k]) for i, (a, e_) in enumerate(zip(m.analysis, m.encoder)) for k in cols
           if not (pd.isna(m.loc[i, k + "_ref"]) and pd.isna(m.loc[i, k])) and abs(m.loc[i, k + "_ref"] - m.loc[i, k]) > 1e-12]
    print("rows compared", len(m), "| mismatches", bad if bad else "none")
