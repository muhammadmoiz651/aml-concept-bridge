"""Amendment 5 BeatAML analyses: covariates by class, label permutation stratified by specimen type and by centre,
within-specimen standardisation, similarity rules, and Table 11 (gene concept scores against manual differential counts).

These analyses were first run as notebook cells in the cloud (23-29 December 2026); this script gathers exactly those
cells, with the same order of random draws, so that every output file of outputs/beataml_audit_b/ can be rebuilt.
It was added to the package in v9 (1 January 2027); the numbers it writes are those of v8.

usage: beataml_audit_b.py <beataml_data_dir> <image_compositions.csv> <out_dir>

Rules for the manual differential counts (Table 11):
  * one specimen per patient: all 443 patients with AML at initial diagnosis and RNA-seq, preferring marrow,
    then blood, then leukapheresis (271 marrow, 159 blood, 13 leukapheresis);
  * the marrow blast percentage is taken from marrow specimens, every other count from peripheral-blood specimens only;
    leukapheresis specimens are not used for any count;
  * counts are converted with pandas.to_numeric(errors="coerce"): a non-numeric entry such as ">90", ">95", "rare"
    or "predominant" becomes missing and the specimen is left out of that comparison only;
  * concept scores are computed over all 443 patients (average-rank normalisation, z-score per marker gene,
    mean z of each concept's genes), so a score does not depend on which counts are present;
  * Spearman correlation (scipy.stats.spearmanr); 95% interval from 2,000 bootstrap resamples of specimens, one
    numpy RandomState(0) shared by the ten comparisons in the order of PAIRS, percentiles 2.5 and 97.5;
  * rank: 1 + the number of the other eight concept scores whose signed correlation with the same count is higher;
  * Holm step-down correction over the ten comparisons.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audit_common import *  # CN, MARKERS, IMG_OF, zcols, corr_rows, fast_bas, concept_scores, image_profiles, assign, metrics

D, compf, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
CLS = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
c0 = pd.read_excel(f"{D}/beataml_wv1to4_clinical.xlsx")
e = pd.read_csv(f"{D}/beataml_waves1to4_norm_exp_dbgap.txt", sep="\t")
e = e[e.biotype == "protein_coding"].drop_duplicates("display_label").set_index("display_label")
e = e[[x for x in e.columns if x.startswith("BA")]]
flow = [("clinical rows (specimens)", len(c0))]
c = c0[c0.dbgap_rnaseq_sample.isin(e.columns)]; flow.append(("with RNA-seq", len(c)))
c = c[c.diseaseStageAtSpecimenCollection == "Initial Diagnosis"]; flow.append(("initial diagnosis", len(c)))
c = c[c.dxAtSpecimenAcquisition.astype(str).str.startswith("ACUTE MYELOID")]; flow.append(("AML diagnosis", len(c)))
c = c.copy(); c["pref"] = c.specimenType.map({"Bone Marrow Aspirate": 0, "Peripheral Blood": 1, "Leukapheresis": 2})
c = c.sort_values(["pref", "dbgap_rnaseq_sample"]).drop_duplicates("dbgap_subject_id"); flow.append(("one specimen per patient", len(c)))
c["y"] = np.where(c.consensusAMLFusions.isin(CLS[1:]), c.consensusAMLFusions, np.where(c.NPM1 == "positive", "NPM1", ""))
allaml = c.copy()
c = c[c.y != ""]; flow.append(("one of the four entities", len(c)))
pd.DataFrame(flow, columns=["step", "n"]).to_csv(f"{od}/specimen_flow_BeatAML.csv", index=False)
genes = e.index.to_numpy(); gi = {g: i for i, g in enumerate(genes)}; mi = [gi[g] for g in MARKERS]
def Rm_of(cc):
    X = e[cc.dbgap_rnaseq_sample].to_numpy(np.float32).T
    R = (pd.DataFrame(X).rank(axis=1).to_numpy(np.float32) - 1) / (X.shape[1] - 1) - 0.5
    return R[:, mi]
Rm = Rm_of(c); y = c.y.to_numpy(); tissue = c.specimenType.to_numpy(); centre = c.centerID.astype(str).to_numpy()
S = concept_scores(zcols(Rm))
comp = pd.read_csv(compf)
pred = {}
for enc in ["dinobloom_b", "dinov2_b"]:
    d = comp[comp.backbone == enc].sort_values("patient"); soft = d[CN].to_numpy(float); plab = d.label.to_numpy()
    prof, ip = image_profiles(soft, plab, CLS); C, p = assign(S, prof, CLS); pred[enc] = (p, prof, ip, plab)

# ---- covariates by class
cov = []
for cl in CLS:
    g = c[c.y == cl]; a_ = pd.to_numeric(g.ageAtDiagnosis, errors="coerce")
    cov.append(dict(cls=cl, n=len(g), age=f"{a_.median():.0f} ({a_.quantile(.25):.0f}-{a_.quantile(.75):.0f})",
                    female=int((g.consensus_sex.astype(str).str.lower() == "female").sum()),
                    marrow=int((g.specimenType == "Bone Marrow Aspirate").sum()), blood=int((g.specimenType == "Peripheral Blood").sum()),
                    leukapheresis=int((g.specimenType == "Leukapheresis").sum()), centres=g.centerID.nunique()))
pd.DataFrame(cov).to_csv(f"{od}/covariates_BeatAML.csv", index=False)

# ---- stratified label permutation and within-specimen standardisation
def strat_perm(y, p, strata, n=1000, seed=0):
    r = np.random.RandomState(seed); yi = np.array([CLS.index(v) for v in y]); pi = np.array([CLS.index(v) for v in p])
    obs = fast_bas(yi, pi, 4); nul = []
    for _ in range(n):
        ys = yi.copy()
        for s in np.unique(strata):
            m = np.where(strata == s)[0]; ys[m] = r.permutation(yi[m])
        nul.append(fast_bas(ys, pi, 4))
    nul = np.array(nul); return obs, nul.mean(), np.percentile(nul, 95), (1 + np.sum(nul >= obs)) / (n + 1)
rows = []
for enc, (p, prof, ip, plab) in pred.items():
    for nm, st in (("specimen type", tissue), ("centre", centre)):
        o, m, p95, pv = strat_perm(y, p, st); rows.append(dict(encoder=enc, stratum=nm, bal_acc=o, null_mean=m, null_p95=p95, p=pv))
    grp = np.where(tissue == "Bone Marrow Aspirate", "BM", "PB")
    Zt = np.zeros_like(Rm)
    for gname in ("BM", "PB"):
        m = grp == gname; Zt[m] = zcols(Rm[m])
    pt = assign(concept_scores(Zt), prof, CLS)[1]; t, _ = metrics(y, pt, CLS)
    rows.append(dict(encoder=enc, stratum="within-specimen standardisation", bal_acc=t["bal_acc"], null_mean=np.nan, null_p95=np.nan, p=np.nan))
pd.DataFrame(rows).round(4).to_csv(f"{od}/stratified_permutation.csv", index=False)

# ---- similarity rules
def cos_rows(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9); B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9); return A @ B.T
def neg_euc(A, B): return -np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
sim = []
for enc, (p, prof, ip, plab) in pred.items():
    raw = np.stack([ip[plab == IMG_OF[k]].mean(0) for k in CLS])
    for rule, Cm in (("Pearson (planned)", corr_rows(S, prof)), ("Cosine", cos_rows(S, prof)), ("Negative Euclidean", neg_euc(S, prof)),
                     ("Pearson, unstandardised profiles", corr_rows(S, raw))):
        t, _ = metrics(y, np.array(CLS)[Cm.argmax(1)], CLS)
        sim.append(dict(encoder=enc, task="BeatAML4", rule=rule, bal_acc=t["bal_acc"], accuracy=t["accuracy"], macro_f1=t["macro_f1"]))
pd.DataFrame(sim).round(4).to_csv(f"{od}/similarity_BeatAML.csv", index=False)

# ---- Table 11: concept scores against manual differential counts (all 443 AML patients)
A = allaml.reset_index(drop=True)
SA = concept_scores(zcols(Rm_of(A)))
PAIRS = [("blast", "%.Blasts.in.BM", "Bone Marrow Aspirate"), ("blast", "%.Blasts.in.PB", "Peripheral Blood"),
         ("monocyte", "%.Monocytes.in.PB", "Peripheral Blood"), ("lymphocyte", "%.Lymphocytes.in.PB", "Peripheral Blood"),
         ("neutrophil", "%.Neutrophils.in.PB", "Peripheral Blood"), ("eosinophil", "%.Eosinophils.in.PB", "Peripheral Blood"),
         ("basophil", "%.Basophils.in.PB", "Peripheral Blood"), ("erythroblast", "%.Nucleated.RBCs.in.PB", "Peripheral Blood"),
         ("myelocyte", "%.Immature.Granulocytes.in.PB", "Peripheral Blood"), ("promyelocyte", "%.Immature.Granulocytes.in.PB", "Peripheral Blood")]
rng = np.random.RandomState(0); rows = []; coerced = []
for conc, col, spec in PAIRS:
    m = (A.specimenType == spec).to_numpy(); x = pd.to_numeric(A[col], errors="coerce").to_numpy(); ok = m & ~np.isnan(x)
    raw_present = m & A[col].notna().to_numpy()
    coerced.append(dict(concept=conc, manual_count=col, specimen=spec, specimens_of_type=int(m.sum()), entry_present=int(raw_present.sum()),
                        non_numeric_set_missing=int((raw_present & ~ok).sum()),
                        non_numeric_values="; ".join(sorted(set(A.loc[raw_present & ~ok, col].astype(str)))), used=int(ok.sum())))
    s = SA[ok, CN.index(conc)]; xv = x[ok]; rho, p = spearmanr(s, xv)
    bs = []
    for _ in range(2000):
        i = rng.randint(0, ok.sum(), ok.sum()); bs.append(spearmanr(s[i], xv[i])[0])
    others = {k: spearmanr(SA[ok, j], xv)[0] for j, k in enumerate(CN)}
    rank = 1 + sum(v > rho for k, v in others.items() if k != conc)
    rows.append(dict(concept=conc, manual_count=col.replace("%.", "% ").replace(".", " "), specimen=spec, n_specimen_type=int(m.sum()), n=int(ok.sum()),
                     spearman=rho, ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5), p=p, rank_among_9_scores=rank))
mv = pd.DataFrame(rows)
o = np.argsort(mv.p.values); ph = np.empty(10); run = 0
for k, i in enumerate(o): run = max(run, min(1, (10 - k) * mv.p.values[i])); ph[i] = run
mv["p_holm"] = ph
mv.to_csv(f"{od}/marker_validity_manual_counts_v2.csv", index=False)
pd.DataFrame(coerced).to_csv(f"{od}/manual_count_coercion.csv", index=False)
j = A[["dbgap_subject_id", "dbgap_rnaseq_sample", "specimenType"] + [p_[1] for p_ in PAIRS[:9]]].copy()
for k, cn in enumerate(CN): j[f"score_{cn}"] = SA[:, k]
j.to_csv(f"{od}/manual_count_join.csv", index=False)
print(mv.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(pd.DataFrame(coerced).to_string(index=False))
