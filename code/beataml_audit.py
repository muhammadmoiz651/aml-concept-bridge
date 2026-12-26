"""beataml_audit.py - Amendment 4 audit for BeatAML (exploratory). usage: beataml_audit.py <data_dir> <image_compositions.csv> <out_dir>
Same cohort rule as beataml_eval.py (amendment 3). Needs numpy, pandas, scipy, scikit-learn, openpyxl."""
import os, sys
import numpy as np, pandas as pd
import sklearn.metrics as skm
from audit_common import *

data, compf, od = sys.argv[1:4]; os.makedirs(od, exist_ok=True)
CLS = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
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
R = (pd.DataFrame(X).rank(axis=1).to_numpy(np.float32) - 1) / (X.shape[1] - 1) - 0.5
mi = [gi[g] for g in MARKERS]; Rm = R[:, mi]
ids = c.dbgap_rnaseq_sample.to_numpy(); tissue = c.specimenType.to_numpy()
print("BeatAML", len(y), pd.Series(y).value_counts().to_dict(), "genes", len(genes))
comp = pd.read_csv(compf)
S = concept_scores(zcols(Rm))
tb = textbook_profile(CLS)
Ct, pt = assign(S, tb, CLS)
rows, per_all, cases, pdiff, concept_rows, marker_rows = [], [], [], [], [], []
P = {}
for enc in ["dinobloom_b", "dinov2_b"]:
    d = comp[comp.backbone == enc].sort_values("patient")
    soft = d[CN].to_numpy(float); plab = d.label.to_numpy()
    prof, ip = image_profiles(soft, plab, CLS)
    C, pred = assign(S, prof, CLS)
    tot, per = metrics(y, pred, CLS)
    lo, hi = boot_ci(y, pred, CLS); flo, fhi = full_pipeline_boot(soft, plab, Rm, y, CLS)
    obs, null, p_lp, exc = label_perm_null(y, pred, CLS)
    mo, rank, nmap = mapping_enumeration(S, y, prof, CLS)
    rn = random_profile_null(S, y, CLS)
    tot_t, per_t = metrics(y, pt, CLS)
    dd, dlo, dhi = paired_boot(y, pred, pt, CLS)
    row = dict(encoder=enc, task="BeatAML4", **tot, ci_lo=lo, ci_hi=hi, fullboot_lo=flo, fullboot_hi=fhi,
               p_label_permutation=p_lp, labelperm_exceed=exc, labelperm_null_mean=null.mean(),
               labelperm_null_p95=np.percentile(null, 95), mapping_rank=f"{rank}/{nmap}",
               p_random_profiles=(1 + np.sum(rn >= tot["bal_acc"])) / (len(rn) + 1),
               textbook_ba=tot_t["bal_acc"], textbook_acc=tot_t["accuracy"], textbook_macro_f1=tot_t["macro_f1"],
               image_minus_textbook=dd, imt_lo=dlo, imt_hi=dhi)
    row["ba_hard_count_composition"] = metrics(y, assign(S, image_profiles(
        d[CN].to_numpy(float) * 0 + np.eye(len(CN))[d[CN].to_numpy(float).argmax(1)], plab, CLS)[0], CLS)[1], CLS)[0]["bal_acc"] \
        if False else np.nan  # hard counts are not available in the composition file (only mean posteriors)
    src_prior = [int(np.sum(plab == IMG_OF[k])) for k in CLS]
    for vname, prior in (("prior_from_AMLHehr", src_prior), ("uniform_prior", [1] * 4)):
        t2, _ = metrics(y, np.array(CLS)[prior_assignment(C, prior)], CLS)
        row[f"ba_{vname}"] = t2["bal_acc"]; row[f"macro_f1_{vname}"] = t2["macro_f1"]; row[f"acc_{vname}"] = t2["accuracy"]
    rows.append(row)
    per_all += [per.assign(encoder=enc, source="image"), per_t.assign(encoder=enc, source="textbook")]
    cases.append(case_table(ids, y, pred, C, CLS).assign(encoder=enc, tissue=tissue))
    pd.DataFrame(skm.confusion_matrix(y, pred, labels=CLS), CLS, CLS).to_csv(f"{od}/confusion_{enc}_BeatAML4.csv")
    # tissue: n, BA, accuracy (pooled normalisation, as in the paper), CI
    for tname in ["Bone Marrow Aspirate", "Peripheral Blood"]:
        m = tissue == tname
        tt, _ = metrics(y[m], pred[m], CLS)
        l2, h2 = boot_ci(y[m], pred[m], CLS)
        rows.append(dict(encoder=enc, task=f"BeatAML4 {tname} only", **tt, ci_lo=l2, ci_hi=h2))
    full, mk = marker_leave_one_out(zcols(Rm), y, prof, CLS)
    marker_rows.append(mk.assign(encoder=enc))
    concept_rows.append(concept_leave_out(S, y, prof, CLS).assign(encoder=enc))
    P[enc] = pred
    print(f"[{enc}] BeatAML4 BA {tot['bal_acc']:.4f} acc {tot['accuracy']:.4f} macroF1 {tot['macro_f1']:.4f} "
          f"| textbook {tot_t['bal_acc']:.4f} | image-textbook {dd:+.3f} [{dlo:+.3f},{dhi:+.3f}]")
d, lo, hi = paired_boot(y, P["dinobloom_b"], P["dinov2_b"], CLS)
pdiff.append(dict(task="BeatAML4", a="dinobloom_b", b="dinov2_b", delta_ba=d, ci_lo=lo, ci_hi=hi))
# gene -> image, fusion-only source profiles from BeatAML (platform comparison with HOVON/MILE fusion-only)
G = []
for enc in ["dinobloom_b", "dinov2_b"]:
    dd_ = comp[comp.backbone == enc].sort_values("patient")
    soft = dd_[CN].to_numpy(float); plab = dd_.label.to_numpy(); ipall = zcols(np.sqrt(soft))
    for name, classes in (("BeatAML4", CLS), ("BeatAML_fusions", FUS)):
        m = np.isin(y, classes); yy = y[m]
        Sx = concept_scores(zcols(Rm[m]))
        prof = zcols(np.stack([Sx[yy == k].mean(0) for k in classes]))
        icls = [IMG_OF[k] for k in classes]; mm = np.isin(plab, icls); t = plab[mm]
        Cg = corr_rows(ipall[mm], prof); pg = np.array(icls)[Cg.argmax(1)]
        tot, per = metrics(t, pg, icls); lo, hi = boot_ci(t, pg, icls)
        obs, null, p_lp, exc = label_perm_null(t, pg, icls)
        r = np.random.RandomState(0); rn = []; ti = np.array([icls.index(v) for v in t])
        for _ in range(1000):
            rs = [r.choice(len(genes), len(s), replace=False) for s in COLSETS]
            Sr = np.stack([zcols(R[m][:, q]).mean(1) for q in rs], 1)
            pr = zcols(np.stack([Sr[yy == k].mean(0) for k in classes]))
            rn.append(fast_bas(ti, corr_rows(ipall[mm], pr).argmax(1), len(icls)))
        rn = np.array(rn)
        G.append(dict(encoder=enc, task="gene2img " + name, **tot, ci_lo=lo, ci_hi=hi, null_mean=rn.mean(),
                      null_p95=np.percentile(rn, 95), p_random_genes=(1 + np.sum(rn >= tot["bal_acc"])) / 1001, p_label_permutation=p_lp))
        pd.DataFrame(skm.confusion_matrix(t, pg, labels=icls), icls, icls).to_csv(f"{od}/confusion_gene2img_{enc}_{name}.csv")
        print(f"[{enc}] gene->image {name}: BA {tot['bal_acc']:.3f} acc {tot['accuracy']:.3f} macroF1 {tot['macro_f1']:.3f} p(random genes) {G[-1]['p_random_genes']:.3f}")
pd.DataFrame(rows).round(4).to_csv(f"{od}/summary_BeatAML.csv", index=False)
pd.DataFrame(G).round(4).to_csv(f"{od}/summary_gene2img_BeatAML.csv", index=False)
pd.concat(per_all).round(4).to_csv(f"{od}/per_class_BeatAML.csv", index=False)
pd.concat(cases).round(5).to_csv(f"{od}/case_level_BeatAML.csv", index=False)
pd.concat(marker_rows).round(4).to_csv(f"{od}/marker_leave_one_out_BeatAML.csv", index=False)
pd.concat(concept_rows).round(4).to_csv(f"{od}/concept_leave_out_ci_BeatAML.csv", index=False)
pd.DataFrame(pdiff).round(4).to_csv(f"{od}/paired_encoder_difference_BeatAML.csv", index=False)
print("done ->", od)
