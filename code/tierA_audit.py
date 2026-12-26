"""
tierA_audit.py - Amendment 4 audit for HOVON and MILE (exploratory; the pre-specified analyses are NOT changed).
Needs only numpy, pandas, scipy, scikit-learn. No GPU. Run from the project folder, same inputs as concept_bridge_v2.py:

  python code/tierA_audit.py --hovon_dir data/hovon_clean --out runs_v4/audit

Writes, per encoder and for both encoders together, CSV files with case-level predictions, confusion matrices,
macro-F1 / precision / recall, nulls, paired differences, ablations and few-label baselines.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import sklearn.metrics as skm

from audit_common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["dinobloom_b", "dinov2_b"])
ap.add_argument("--lmu_features", default="features_lmu")
ap.add_argument("--aml_features", default="features_aml")
ap.add_argument("--hovon_dir", default="data/hovon_clean")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--nnull", type=int, default=1000)
ap.add_argument("--draws", type=int, default=200, help="few-label baseline random label draws")
ap.add_argument("--out", default="runs_v4/audit")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
EXPECT = {("dinobloom_b", "HOVON4"): 0.506, ("dinobloom_b", "MILE4"): 0.596,
          ("dinov2_b", "HOVON4"): 0.497, ("dinov2_b", "MILE4"): 0.401}  # paper v4, Table 6

# ------------------------------------------------------------------ gene cohorts
def load(d, n):
    e = pd.read_csv(os.path.join(d, f"{n}_expr_symbols.csv.gz"), index_col=0)
    l = pd.read_csv(os.path.join(d, f"{n}_labels.csv")).set_index("sample").subtype
    return e, l


he, hl = load(a.hovon_dir, "hovon")
me, ml = load(a.mile_dir, "mile")
assert not he.isna().any().any(), "HOVON still has missing values: run drop_missing_genes.py and use data/hovon_clean"
genes = sorted(set(he.columns) & set(me.columns))
gi = {g: i for i, g in enumerate(genes)}
miss = [g for g in MARKERS if g not in gi]
assert not miss, f"markers missing: {miss}"
mi = [gi[g] for g in MARKERS]
print(f"shared genes {len(genes)}")


def prep(e, l, classes):
    ids = [s for s in e.index if l.get(s) in classes]
    R = rank_norm(e.loc[ids, genes].to_numpy(np.float32))
    return ids, np.array([l[s] for s in ids]), R


cohorts = {}
for nm, (e, l, cl) in dict(HOVON=(he, hl, ["NPM1"] + FUS), MILE=(me, ml, FUS + ["Normal BM"])).items():
    ids, y, R = prep(e, l, cl)
    cohorts[nm] = dict(ids=ids, y=y, R=R, Rm=R[:, mi])
TASKS = [("HOVON4", "HOVON", ["NPM1"] + FUS), ("MILE4", "MILE", FUS + ["Normal BM"]),
         ("HOVON3", "HOVON", FUS), ("MILE3", "MILE", FUS)]

# ------------------------------------------------------------------ image side, per encoder
comp_store = {}


def image_side(bb):
    Xl = np.load(os.path.join(a.lmu_features, bb, "feats.npy")).astype(np.float32)
    il = pd.read_csv(os.path.join(a.lmu_features, bb, "index.csv"))
    c_of = {k: c for c, (ks, _) in CONCEPTS.items() for k in ks}
    keep = il.label.isin(c_of).to_numpy()
    yl = il.label[keep].map(c_of).map(CN.index).to_numpy()
    sc = StandardScaler().fit(Xl[keep])
    Xs = sc.transform(Xl[keep])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    gs = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1.0]},
                      cv=cv, scoring="balanced_accuracy", n_jobs=-1).fit(Xs, yl)
    # detector diagnostics on held-out folds (cells are split at random: the LMU release has no patient IDs)
    Pcv = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced", C=gs.best_params_["C"]),
                            Xs, yl, cv=cv, method="predict_proba", n_jobs=-1)
    pc = Pcv.argmax(1)
    rows = []
    for k, c in enumerate(CN):
        t = yl == k
        tp = np.sum(t & (pc == k)); fp = np.sum(~t & (pc == k)); fn = np.sum(t & (pc != k))
        rows.append(dict(concept=c, cells=int(t.sum()), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                         brier=float(np.mean((Pcv[:, k] - t) ** 2)), mean_posterior_true=float(Pcv[t, k].mean())))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(a.out, f"detector_diagnostics_{bb}.csv"), index=False)
    Xa = np.load(os.path.join(a.aml_features, bb, "feats.npy")).astype(np.float32)
    ia = pd.read_csv(os.path.join(a.aml_features, bb, "index.csv"))
    P = gs.best_estimator_.predict_proba(sc.transform(Xa))
    pats = ia.groupby("subject").indices
    pid = sorted(pats)
    soft = np.stack([P[pats[s]].mean(0) for s in pid])
    hard = np.stack([np.bincount(P[pats[s]].argmax(1), minlength=len(CN)) / len(pats[s]) for s in pid])
    plab = ia.groupby("subject").label.first().loc[pid].to_numpy()
    ncell = np.array([len(pats[s]) for s in pid])
    pd.DataFrame(dict(patient=pid, label=plab, cells=ncell)).to_csv(os.path.join(a.out, f"cells_per_patient_{bb}.csv"), index=False)
    pd.DataFrame(soft, columns=CN).assign(patient=pid, label=plab).to_csv(os.path.join(a.out, f"composition_soft_{bb}.csv"), index=False)
    print(f"[{bb}] detector CV BA {gs.best_score_:.3f}, C={gs.best_params_['C']}, patients {len(pid)}")
    return dict(soft=soft, hard=hard, plab=plab, pid=np.array(pid))


per_bb = {}
for bb in a.backbones:
    im = image_side(bb)
    comp_store[bb] = im
    summary, percls, cases, paired, concept_rows, marker_rows, nullrows = [], [], [], [], [], [], []
    preds = {}
    for name, ch, classes in TASKS:
        c = cohorts[ch]
        m = np.isin(c["y"], classes)
        y, Rm, ids = c["y"][m], c["Rm"][m], np.array(c["ids"])[m]
        Z = zcols(Rm)
        S = concept_scores(Z)
        prof, ip = image_profiles(im["soft"], im["plab"], classes)
        C, pred = assign(S, prof, classes)
        tot, per = metrics(y, pred, classes)
        lo, hi = boot_ci(y, pred, classes, a.boot)
        flo, fhi = full_pipeline_boot(im["soft"], im["plab"], Rm, y, classes, a.boot)
        obs, null, p_lp, exc = label_perm_null(y, pred, classes, a.nnull)
        mo, rank, nmap = mapping_enumeration(S, y, prof, classes)
        rnull = random_profile_null(S, y, classes, a.nnull)
        tb = textbook_profile(classes)
        Ct, pt = assign(S, tb, classes)
        tot_t, per_t = metrics(y, pt, classes)
        d, dlo, dhi = paired_boot(y, pred, pt, classes, a.boot)
        row = dict(encoder=bb, task=name, **tot, ci_lo=lo, ci_hi=hi, fullboot_lo=flo, fullboot_hi=fhi,
                   p_label_permutation=p_lp, labelperm_exceed=exc, labelperm_null_mean=null.mean(),
                   labelperm_null_p95=np.percentile(null, 95), mapping_rank=f"{rank}/{nmap}",
                   p_random_profiles=(1 + np.sum(rnull >= tot["bal_acc"])) / (len(rnull) + 1),
                   textbook_ba=tot_t["bal_acc"], textbook_acc=tot_t["accuracy"], textbook_macro_f1=tot_t["macro_f1"],
                   image_minus_textbook=d, imt_lo=dlo, imt_hi=dhi)
        # exploratory variants of the assignment rule
        for vname, S2, prof2, extra in (
                ("hard_count_composition", S, image_profiles(im["hard"], im["plab"], classes)[0], None),):
            C2, p2 = assign(S2, prof2, classes)
            row[f"ba_{vname}"] = metrics(y, p2, classes)[0]["bal_acc"]
        src_prior = [int(np.sum(im["plab"] == IMG_OF[k])) for k in classes]
        for vname, prior in (("prior_from_AMLHehr", src_prior), ("uniform_prior", [1] * len(classes))):
            pi_ = prior_assignment(C, prior)
            t2, _ = metrics(y, np.array(classes)[pi_], classes)
            row[f"ba_{vname}"] = t2["bal_acc"]; row[f"macro_f1_{vname}"] = t2["macro_f1"]; row[f"acc_{vname}"] = t2["accuracy"]
        # inductive sensitivity: standardise the target with the OTHER cohort's marker mean/SD
        other = cohorts["MILE" if ch == "HOVON" else "HOVON"]["Rm"]
        Zi = (Rm - other.mean(0)) / (other.std(0) + 1e-9)
        pr_i = assign(concept_scores(Zi), prof, classes)[1]
        row["ba_standardised_with_other_cohort"] = metrics(y, pr_i, classes)[0]["bal_acc"]
        row["accuracy_standardised_with_other_cohort"] = metrics(y, pr_i, classes)[0]["accuracy"]
        if (bb, name) in EXPECT and abs(tot["bal_acc"] - EXPECT[(bb, name)]) > 0.0015:
            print(f"WARNING {bb} {name}: BA {tot['bal_acc']:.4f} differs from paper {EXPECT[(bb, name)]}")
        summary.append(row)
        percls.append(per.assign(encoder=bb, task=name, source="image"))
        percls.append(per_t.assign(encoder=bb, task=name, source="textbook"))
        cases.append(case_table(ids, y, pred, C, classes).assign(encoder=bb, task=name))
        pd.DataFrame(skm.confusion_matrix(y, pred, labels=classes),
                     index=classes, columns=classes).to_csv(os.path.join(a.out, f"confusion_{bb}_{name}.csv"))
        preds[name] = (y, pred, pt)
        # markers and concepts
        full, mk = marker_leave_one_out(Z, y, prof, classes)
        marker_rows.append(mk.assign(encoder=bb, task=name))
        concept_rows.append(concept_leave_out(S, y, prof, classes, a.boot).assign(encoder=bb, task=name))
        print(f"[{bb}] {name}: BA {tot['bal_acc']:.3f} acc {tot['accuracy']:.3f} macroF1 {tot['macro_f1']:.3f} "
              f"| textbook {tot_t['bal_acc']:.3f} | image-textbook {d:+.3f} [{dlo:+.3f},{dhi:+.3f}]")
    pd.DataFrame(summary).round(4).to_csv(os.path.join(a.out, f"summary_img2gene_{bb}.csv"), index=False)
    pd.concat(percls).round(4).to_csv(os.path.join(a.out, f"per_class_{bb}.csv"), index=False)
    pd.concat(cases).round(5).to_csv(os.path.join(a.out, f"case_level_img2gene_{bb}.csv"), index=False)
    pd.concat(marker_rows).round(4).to_csv(os.path.join(a.out, f"marker_leave_one_out_{bb}.csv"), index=False)
    pd.concat(concept_rows).round(4).to_csv(os.path.join(a.out, f"concept_leave_out_ci_{bb}.csv"), index=False)
    per_bb[bb] = dict(preds=preds, summary=pd.DataFrame(summary))

    # ------------------------------------------------------------ gene -> image (exploratory fusion-only and primary)
    gi_rows, gcases = [], []
    ip_all = zcols(np.sqrt(im["soft"]))
    G = [("PRIMARY_HOVON4", "HOVON", ["NPM1"] + FUS, None), ("HOVON5", "HOVON", ["NPM1"] + FUS, "MILE"),
         ("HOVON_fusions", "HOVON", FUS, None), ("MILE_fusions", "MILE", FUS, None)]
    for name, ch, classes, add_normal in G:
        c = cohorts[ch]
        m = np.isin(c["y"], classes)
        y, Rm_ = c["y"][m], c["Rm"][m]
        S = concept_scores(zcols(Rm_))
        cls = list(classes)
        prof = np.stack([S[y == k].mean(0) for k in cls])
        if add_normal:  # control class from MILE normal marrow, as in the 5-class variant
            cm_ = cohorts["MILE"]; nm = cm_["y"] == "Normal BM"
            Sn = concept_scores(zcols(cm_["Rm"]))[nm]
            prof = np.vstack([prof, Sn.mean(0)]); cls = cls + ["Normal BM"]
        prof = zcols(prof)
        icls = [IMG_OF[k] for k in cls]
        mm = np.isin(im["plab"], icls)
        t = im["plab"][mm]
        Cg = corr_rows(ip_all[mm], prof)
        pg = np.array(icls)[Cg.argmax(1)]
        tot, per = metrics(t, pg, icls)
        lo, hi = boot_ci(t, pg, icls, a.boot)
        obs, null, p_lp, exc = label_perm_null(t, pg, icls, a.nnull)
        # random-gene-set null (same recipe as the paper): same set sizes, genes drawn from all shared genes
        Rc = c["R"][m]
        ti = np.array([icls.index(v) for v in t])
        rn = []
        r = np.random.RandomState(0)
        for _ in range(a.nnull):
            rs = [r.choice(len(genes), len(s), replace=False) for s in COLSETS]
            Sr = np.stack([zcols(Rc[:, q]).mean(1) for q in rs], 1)
            pr = [Sr[y == k].mean(0) for k in classes]
            if add_normal:
                Rn = cohorts["MILE"]["R"]
                Sn_r = np.stack([zcols(Rn[:, q]).mean(1) for q in rs], 1)[cohorts["MILE"]["y"] == "Normal BM"]
                pr.append(Sn_r.mean(0))
            pr = zcols(np.array(pr))
            rn.append(fast_bas(ti, corr_rows(ip_all[mm], pr).argmax(1), len(icls)))
        rn = np.array(rn)
        gi_rows.append(dict(encoder=bb, task=name, **tot, ci_lo=lo, ci_hi=hi, null_mean=rn.mean(),
                            null_p95=np.percentile(rn, 95), p_random_genes=(1 + np.sum(rn >= tot["bal_acc"])) / (len(rn) + 1),
                            p_label_permutation=p_lp))
        gcases.append(case_table(np.array(im["pid"])[mm], t, pg, Cg, icls).assign(encoder=bb, task=name))
        per.assign(encoder=bb, task=name).round(4).to_csv(os.path.join(a.out, f"per_class_gene2img_{bb}_{name}.csv"), index=False)
        pd.DataFrame(skm.confusion_matrix(t, pg, labels=icls), index=icls, columns=icls).to_csv(
            os.path.join(a.out, f"confusion_gene2img_{bb}_{name}.csv"))
        print(f"[{bb}] gene->image {name}: BA {tot['bal_acc']:.3f} acc {tot['accuracy']:.3f} macroF1 {tot['macro_f1']:.3f} p(random genes) {gi_rows[-1]['p_random_genes']:.3f}")
    pd.DataFrame(gi_rows).round(4).to_csv(os.path.join(a.out, f"summary_gene2img_{bb}.csv"), index=False)
    pd.concat(gcases).round(5).to_csv(os.path.join(a.out, f"case_level_gene2img_{bb}.csv"), index=False)

# ------------------------------------------------------------------ encoder differences (paired) and concordance
if len(a.backbones) == 2:
    b1, b2 = a.backbones
    rows = []
    for name, ch, classes in TASKS:
        y, p1, _ = per_bb[b1]["preds"][name]
        _, p2, _ = per_bb[b2]["preds"][name]
        d, lo, hi = paired_boot(y, p1, p2, classes, a.boot)
        rows.append(dict(task=name, a=b1, b=b2, delta_ba=d, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(a.out, "paired_encoder_difference.csv"), index=False)
    cc = comp_store
    conc = [dict(concept=c, spearman_patients=spearmanr(cc[b1]["soft"][:, k], cc[b2]["soft"][:, k])[0]) for k, c in enumerate(CN)]
    pd.DataFrame(conc).round(3).to_csv(os.path.join(a.out, "encoder_composition_concordance.csv"), index=False)

# ------------------------------------------------------------------ few-label baselines (no images)
def nearest_centroid_draws(R, y, classes, k, rest_eval=True, topvar=None, draws=200, seed=0):
    r = np.random.RandomState(seed)
    X = R if topvar is None else R[:, topvar]
    K = len(classes); yi = np.array([classes.index(v) for v in y]); out = []
    for _ in range(draws):
        lab = np.concatenate([r.choice(np.where(yi == j)[0], k, replace=False) for j in range(K)])
        rest = np.setdiff1d(np.arange(len(y)), lab)
        if len(set(yi[rest])) < K:
            continue
        cent = np.stack([X[lab[yi[lab] == j]].mean(0) for j in range(K)])
        out.append(fast_bas(yi[rest], corr_rows(X[rest], cent).argmax(1), K))
    return np.array(out)


fl = []
for ch, classes in (("HOVON", ["NPM1"] + FUS), ("MILE", FUS)):
    c = cohorts[ch]; m = np.isin(c["y"], classes)
    R, y = c["R"][m], c["y"][m]
    top = np.argsort(R.var(0))[::-1][:2000]  # label-free selection over all unlabelled samples
    for k in (1, 2, 4, 8):
        for vname, tv in (("all_genes", None), ("top2000_variance_unlabelled", top)):
            v = nearest_centroid_draws(R, y, classes, k, topvar=tv, draws=a.draws)
            fl.append(dict(cohort=ch, labels_per_class=k, features=vname, mean_ba=v.mean(),
                           p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5), draws=len(v)))
pd.DataFrame(fl).round(4).to_csv(os.path.join(a.out, "few_label_nearest_centroid.csv"), index=False)
print("done ->", a.out)
