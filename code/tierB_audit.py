"""
tierB_audit.py - second exploratory audit in response to review (Amendment 5). Planned analyses are NOT changed.
Needs numpy, pandas, scipy, scikit-learn (no GPU). Run from the project folder AFTER tierA_audit.py:

  python code/tierB_audit.py --audit runs_v4/audit --out runs_v4/audit_b

Optional: --hehr_meta <path to AML-Hehr metadata .xlsx/.csv from TCIA> for a calibration check against blood counts.

Writes:
  detector_nested_<bb>.csv            nested 5x5 CV (scaling and C chosen inside each outer training fold)
  detector_confusion_<bb>.csv         pooled outer-fold confusion matrix of the nine concepts
  similarity_sensitivity.csv          Pearson (planned) vs cosine, Euclidean and unstandardised profiles
  few_label_logreg.csv                L2 logistic regression with 1/2/4/8 labels per class, 200 draws
  cohort_flow.csv, covariates_*.csv   sample counts and available covariates by class
  mil_runs_found.csv                  per-fold results of earlier MIL runs, if any runs.csv files exist
  hehr_meta_*.csv                     only with --hehr_meta
"""
import argparse
import glob
import gzip
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["dinobloom_b", "dinov2_b"])
ap.add_argument("--lmu_features", default="features_lmu")
ap.add_argument("--hovon_dir", default="data/hovon_clean")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--audit", default="runs_v4/audit", help="output folder of tierA_audit.py")
ap.add_argument("--hehr_meta", default=None)
ap.add_argument("--draws", type=int, default=200)
ap.add_argument("--skip_detector", action="store_true")
ap.add_argument("--out", default="runs_v4/audit_b")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W = lambda df, f: df.to_csv(os.path.join(a.out, f), index=False)


# ------------------------------------------------------------------ gene cohorts (same as tierA_audit.py)
def load(d, n):
    e = pd.read_csv(os.path.join(d, f"{n}_expr_symbols.csv.gz"), index_col=0)
    l = pd.read_csv(os.path.join(d, f"{n}_labels.csv")).set_index("sample").subtype
    return e, l


he, hl = load(a.hovon_dir, "hovon")
me, ml = load(a.mile_dir, "mile")
genes = sorted(set(he.columns) & set(me.columns))
gi = {g: i for i, g in enumerate(genes)}
mi = [gi[g] for g in MARKERS]
cohorts = {}
for nm, (e, l, cl) in dict(HOVON=(he, hl, ["NPM1"] + FUS), MILE=(me, ml, FUS + ["Normal BM"])).items():
    ids = [s for s in e.index if l.get(s) in cl]
    R = rank_norm(e.loc[ids, genes].to_numpy(np.float32))
    cohorts[nm] = dict(ids=ids, y=np.array([l[s] for s in ids]), R=R, Rm=R[:, mi])
print(f"shared genes {len(genes)}; HOVON {len(cohorts['HOVON']['y'])}, MILE {len(cohorts['MILE']['y'])}")

# ------------------------------------------------------------------ 1. cohort flow
flow = []
for nm, e, l in (("HOVON", he, hl), ("MILE", me, ml)):
    flow.append(dict(cohort=nm, step="samples with expression", n=len(e)))
    for k, v in l.reindex(e.index).fillna("(no label / dropped)").value_counts().items():
        flow.append(dict(cohort=nm, step=f"label: {k}", n=int(v)))
W(pd.DataFrame(flow), "cohort_flow.csv")
print("cohort flow written")


# ------------------------------------------------------------------ 2. covariates from GEO series matrices, if present
def geo_meta(pattern):
    fs = [f for f in glob.glob(pattern, recursive=True) if f.endswith(".gz")]
    if not fs:
        return None, None
    f = fs[0]; gsm, chars, src = None, [], None
    with gzip.open(f, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!Sample_source_name_ch1"):
                src = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                break
    meta = [{} for _ in gsm]
    for row in chars:
        for j, cell in enumerate(row):
            if ":" in cell:
                k, v = cell.split(":", 1); meta[j][k.strip().lower()] = v.strip()
    m = pd.DataFrame(meta, index=gsm)
    if src: m["source_name"] = src
    return m, f


for nm, pat in (("HOVON", "data/**/GSE14468*series_matrix*.txt.gz"), ("MILE", "data/**/GSE13159*series_matrix*.txt.gz")):
    m, f = geo_meta(pat)
    if m is None:
        print(f"[{nm}] no series matrix found under data/ - covariates skipped"); continue
    c = cohorts[nm]; m = m.reindex(c["ids"]); m["class"] = c["y"]
    keep = [k for k in m.columns if re.search(r"age|sex|gender|tissue|source|cell type|centre|center|wbc|blast", k)]
    print(f"[{nm}] covariate keys used: {keep}  (from {f})")
    rows = []
    for k in keep:
        v = m[k]
        num = pd.to_numeric(v.astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")
        for cl, g in m.groupby("class"):
            if num.notna().mean() > 0.8 and not re.search(r"sex|gender|tissue|source|type", k):
                x = num[g.index]
                rows.append(dict(variable=k, cls=cl, n=int(x.notna().sum()), summary=f"median {x.median():.1f} (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f})"))
            else:
                vc = g[k].fillna("NA").str.lower().value_counts()
                rows.append(dict(variable=k, cls=cl, n=int(len(g)), summary="; ".join(f"{i} {j}" for i, j in vc.head(4).items())))
    W(pd.DataFrame(rows), f"covariates_{nm}.csv")

# ------------------------------------------------------------------ 3. similarity sensitivity (image->gene and primary gene->image)
def cos_rows(A, B):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9); B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return A @ B.T


def neg_euc(A, B):
    return -np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


TASKS = [("HOVON4", "HOVON", ["NPM1"] + FUS), ("MILE4", "MILE", FUS + ["Normal BM"]),
         ("HOVON3", "HOVON", FUS), ("MILE3", "MILE", FUS)]
sim = []
for bb in a.backbones:
    cp = pd.read_csv(os.path.join(a.audit, f"composition_soft_{bb}.csv"))
    soft, plab = cp[CN].to_numpy(), cp["label"].to_numpy()
    ip = zcols(np.sqrt(soft))
    for name, ch, classes in TASKS:
        c = cohorts[ch]; m = np.isin(c["y"], classes); y = c["y"][m]
        S = concept_scores(zcols(c["Rm"][m]))
        prof = zcols(np.stack([ip[plab == IMG_OF[k]].mean(0) for k in classes]))
        raw = np.stack([ip[plab == IMG_OF[k]].mean(0) for k in classes])  # not re-standardised across classes
        for rule, Cm in (("Pearson (planned)", corr_rows(S, prof)), ("Cosine", cos_rows(S, prof)),
                         ("Negative Euclidean", neg_euc(S, prof)), ("Pearson, unstandardised profiles", corr_rows(S, raw))):
            pr = np.array(classes)[Cm.argmax(1)]
            t, _ = metrics(y, pr, classes)
            sim.append(dict(encoder=bb, direction="image->gene", task=name, rule=rule, bal_acc=t["bal_acc"], accuracy=t["accuracy"], macro_f1=t["macro_f1"]))
    # primary gene->image
    c = cohorts["HOVON"]; cls = ["NPM1"] + FUS; m = np.isin(c["y"], cls); y = c["y"][m]
    S = concept_scores(zcols(c["Rm"][m]))
    raw = np.stack([S[y == k].mean(0) for k in cls]); prof = zcols(raw)
    icls = [IMG_OF[k] for k in cls]; mm = np.isin(plab, icls); t_ = plab[mm]
    for rule, Cm in (("Pearson (planned)", corr_rows(ip[mm], prof)), ("Cosine", cos_rows(ip[mm], prof)),
                     ("Negative Euclidean", neg_euc(ip[mm], prof)), ("Pearson, unstandardised profiles", corr_rows(ip[mm], raw))):
        pr = np.array(icls)[Cm.argmax(1)]
        t, _ = metrics(t_, pr, icls)
        sim.append(dict(encoder=bb, direction="gene->image", task="PRIMARY_HOVON4", rule=rule, bal_acc=t["bal_acc"], accuracy=t["accuracy"], macro_f1=t["macro_f1"]))
W(pd.DataFrame(sim).round(4), "similarity_sensitivity.csv")
print(pd.DataFrame(sim).round(3).to_string())

# ------------------------------------------------------------------ 4. few-label regularised logistic regression
fl = []
for ch, classes in (("HOVON", ["NPM1"] + FUS), ("MILE", FUS)):
    c = cohorts[ch]; m = np.isin(c["y"], classes); R, y = c["R"][m], c["y"][m]
    top = np.argsort(R.var(0))[::-1][:2000]  # label-free selection over all unlabelled samples
    X = StandardScaler().fit_transform(R[:, top])
    yi = np.array([classes.index(v) for v in y]); K = len(classes)
    for k in (1, 2, 4, 8):
        r = np.random.RandomState(0); v = []
        for _ in range(a.draws):
            lab = np.concatenate([r.choice(np.where(yi == j)[0], k, replace=False) for j in range(K)])
            rest = np.setdiff1d(np.arange(len(y)), lab)
            mdl = LogisticRegression(C=1.0, max_iter=2000).fit(X[lab], yi[lab])
            v.append(fast_bas(yi[rest], mdl.predict(X[rest]), K))
        v = np.array(v)
        fl.append(dict(cohort=ch, labels_per_class=k, mean_ba=v.mean(), sd=v.std(), p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5), draws=len(v)))
W(pd.DataFrame(fl).round(4), "few_label_logreg.csv")
print(pd.DataFrame(fl).round(3).to_string())

# ------------------------------------------------------------------ 5. MIL runs from earlier steps (variance across folds)
found = []
for f in glob.glob("runs*/**/runs.csv", recursive=True):
    try:
        d = pd.read_csv(f); d.insert(0, "file", f); found.append(d)
    except Exception as ex:
        print("could not read", f, ex)
if found:
    allr = pd.concat(found, ignore_index=True); W(allr, "mil_runs_found.csv")
    num = allr.select_dtypes("number").columns
    print(allr.groupby("file")[list(num)].agg(["mean", "std", "count"]).round(3).T.to_string()[:4000])
else:
    print("no runs.csv files found under runs*/")
for f in glob.glob("runs*/**/*molecular*/*.csv", recursive=True) + glob.glob("runs*/**/*mlp*/*.csv", recursive=True):
    print("MLP-like result file:", f)

# ------------------------------------------------------------------ 6. AML-Hehr metadata (optional)
if a.hehr_meta:
    f = a.hehr_meta
    sheets = pd.read_excel(f, sheet_name=None) if f.endswith("xlsx") else {"csv": pd.read_csv(f)}
    for sn, df in sheets.items():
        print(f"[hehr_meta] sheet {sn}: {df.shape}; columns: {list(df.columns)}")
        pd.DataFrame(dict(column=df.columns, example=[str(df[c].dropna().iloc[0]) if df[c].notna().any() else "" for c in df.columns])).to_csv(
            os.path.join(a.out, f"hehr_meta_columns_{sn}.csv"), index=False)
    cp = pd.read_csv(os.path.join(a.audit, f"composition_soft_{a.backbones[0]}.csv"))
    codes = cp.patient.str.split("/").str[-1].str.upper()
    best = None
    for sn, df in sheets.items():
        for col in df.columns:
            vals = df[col].astype(str).str.strip().str.upper()
            hit = codes.isin(set(vals)).mean()
            if best is None or hit > best[0]:
                best = (hit, sn, col)
    print(f"[hehr_meta] best patient-ID column: {best}")
    if best and best[0] > 0.5:
        hit, sn, col = best
        df = sheets[sn].copy(); df["_id"] = df[col].astype(str).str.strip().str.upper()
        KEY = {"blast": r"blast", "promyelocyte": r"promyelo", "myelocyte": r"^(?!.*promyelo).*myelo|metamyelo",
               "neutrophil": r"neutro|segment|band|granulo", "monocyte": r"mono", "eosinophil": r"eosin",
               "basophil": r"basop", "lymphocyte": r"lymph", "erythroblast": r"erythroblast|normoblast|nrbc"}
        rows, cov = [], []
        for bb in a.backbones:
            cp = pd.read_csv(os.path.join(a.audit, f"composition_soft_{bb}.csv"))
            cp["_id"] = cp.patient.str.split("/").str[-1].str.upper()
            mg = cp.merge(df, on="_id", how="inner")
            for cname, pat in KEY.items():
                for mc in [c for c in df.columns if re.search(pat, str(c), re.I)]:
                    x = pd.to_numeric(mg[mc], errors="coerce")
                    ok = x.notna()
                    if ok.sum() >= 20:
                        rho, p = spearmanr(mg.loc[ok, cname], x[ok])
                        rows.append(dict(encoder=bb, concept=cname, manual_column=mc, n=int(ok.sum()), spearman=rho, p=p,
                                         mae_percentage_points=float(np.mean(np.abs(mg.loc[ok, cname] * 100 - x[ok])))))
        W(pd.DataFrame(rows).round(4), "hehr_meta_calibration.csv")
        print(pd.DataFrame(rows).round(3).to_string())
        mg = cp.merge(df, on="_id", how="inner")
        for k in [c for c in df.columns if re.search(r"age|sex|gender", str(c), re.I)]:
            for cl, g in mg.groupby("label"):
                x = pd.to_numeric(g[k], errors="coerce")
                s = f"median {x.median():.0f} (IQR {x.quantile(.25):.0f}-{x.quantile(.75):.0f})" if x.notna().mean() > 0.8 else \
                    "; ".join(f"{i} {j}" for i, j in g[k].astype(str).str.lower().value_counts().head(3).items())
                cov.append(dict(variable=k, cls=cl, n=len(g), summary=s))
        W(pd.DataFrame(cov), "covariates_AMLHehr.csv")

# ------------------------------------------------------------------ 7. nested detector CV (slowest part, last)
if not a.skip_detector:
    for bb in a.backbones:
        Xl = np.load(os.path.join(a.lmu_features, bb, "feats.npy")).astype(np.float32)
        il = pd.read_csv(os.path.join(a.lmu_features, bb, "index.csv"))
        c_of = {k: c for c, (ks, _) in CONCEPTS.items() for k in ks}
        keep = il.label.isin(c_of).to_numpy()
        X, yl = Xl[keep], il.label[keep].map(c_of).map(CN.index).to_numpy()
        outer = StratifiedKFold(5, shuffle=True, random_state=1)
        pred = np.zeros_like(yl); rows = []
        for f, (tr, te) in enumerate(outer.split(X, yl)):
            gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
                              {"logisticregression__C": [0.01, 0.1, 1.0]}, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              scoring="balanced_accuracy", n_jobs=-1).fit(X[tr], yl[tr])
            pred[te] = gs.predict(X[te])
            rows.append(dict(fold=f, C=gs.best_params_["logisticregression__C"], bal_acc=fast_bas(yl[te], pred[te], len(CN))))
            print(f"[{bb}] nested fold {f}: C={rows[-1]['C']} BA {rows[-1]['bal_acc']:.3f}")
        d = pd.DataFrame(rows); d.loc[len(d)] = dict(fold="mean", C=np.nan, bal_acc=d.bal_acc.mean())
        d.loc[len(d)] = dict(fold="sd", C=np.nan, bal_acc=d.bal_acc.iloc[:5].std())
        r = np.random.RandomState(0)
        bs = [fast_bas(yl[i], pred[i], len(CN)) for i in (r.randint(0, len(yl), len(yl)) for _ in range(1000))]
        d.loc[len(d)] = dict(fold="pooled BA [2.5, 97.5 pct of 1000 cell bootstraps]", C=np.nan,
                             bal_acc=f"{fast_bas(yl, pred, len(CN)):.4f} [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]")
        W(d, f"detector_nested_{bb}.csv")
        cm = pd.crosstab(pd.Series(np.array(CN)[yl], name="true"), pd.Series(np.array(CN)[pred], name="predicted")).reindex(index=CN, columns=CN, fill_value=0)
        cm.to_csv(os.path.join(a.out, f"detector_confusion_{bb}.csv"))
print("done ->", a.out)
