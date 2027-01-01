# ===== Independent rerun kit: core analysis (called from the notebook) =====
import gzip, io, os, re, subprocess, sys, time, urllib.request
import numpy as np, pandas as pd

WORK = os.environ.get("KIT_WORK", ".")
DL = os.path.join(WORK, "downloads"); os.makedirs(DL, exist_ok=True)
sys.path.insert(0, WORK)
from audit_common import CONCEPTS, CN, MARKERS, IMG_OF, zcols, rank_norm, corr_rows  # noqa: E402

URLS = {
    "GSE14468_series_matrix.txt.gz": ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE14nnn/GSE14468/matrix/GSE14468_series_matrix.txt.gz"],
    "GPL570.annot.gz": ["https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz"],
    "beataml_waves1to4_norm_exp_dbgap.txt": ["https://media.githubusercontent.com/media/biodev/beataml2.0_data/main/beataml_waves1to4_norm_exp_dbgap.txt",
                                             "https://github.com/biodev/beataml2.0_data/raw/main/beataml_waves1to4_norm_exp_dbgap.txt"],
    "beataml_wv1to4_clinical.xlsx": ["https://media.githubusercontent.com/media/biodev/beataml2.0_data/main/beataml_wv1to4_clinical.xlsx",
                                     "https://github.com/biodev/beataml2.0_data/raw/main/beataml_wv1to4_clinical.xlsx"],
}


def download_all():
    for name, urls in URLS.items():
        dest = os.path.join(DL, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 100000:
            print(f"have {name} ({os.path.getsize(dest)/1e6:.1f} MB)"); continue
        for u in urls:
            for attempt in range(3):
                try:
                    print(f"downloading {name} ...", flush=True)
                    urllib.request.urlretrieve(u, dest)
                    if os.path.getsize(dest) > 100000:
                        break
                except Exception as ex:
                    print("  retry:", ex); time.sleep(5)
            if os.path.exists(dest) and os.path.getsize(dest) > 100000:
                print(f"  ok ({os.path.getsize(dest)/1e6:.1f} MB)"); break
        else:
            raise SystemExit(f"Could not download {name}. Is Internet switched ON in the notebook settings?")


# ---------------- HOVON preparation (same rules as code/hovon_prepare.py and code/drop_missing_genes.py)
def prepare_hovon():
    mpath = os.path.join(DL, "GSE14468_series_matrix.txt.gz")
    gsm, chars, start, end = None, [], None, None
    with gzip.open(mpath, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("!Sample_geo_accession"):
                gsm = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                start = i + 1
            elif line.startswith("!series_matrix_table_end"):
                end = i; break
    meta = [{} for _ in gsm]
    for row in chars:
        for j, cell in enumerate(row):
            if ":" in cell:
                k, v = cell.split(":", 1); meta[j][k.strip().lower()] = v.strip()
    meta = pd.DataFrame(meta, index=gsm)
    keys = list(meta.columns)
    find = lambda *ps: next((k for k in keys if any(re.search(p, k) for p in ps)), None)
    kkar, knpm = find(r"^karyotype$", r"karyotype", r"cytogenetic"), find(r"^npm1$", r"npm1")
    pos = lambda v: (str(v).strip().lower() in {"1", "yes", "y", "true", "positive", "pos", "mutated", "mut", "+"}
                     or str(v).strip().lower().startswith("pos") or str(v).strip().lower().startswith("mut"))

    def lab(r):
        k = str(r[kkar]).lower().replace(" ", "")
        if "8;21" in k: return "RUNX1-RUNX1T1"
        if "15;17" in k: return "PML-RARA"
        if "inv(16)" in k or "idt(16)" in k or "16;16" in k or k in ("inv16", "idt16"): return "CBFB-MYH11"
        return "NPM1" if pos(r[knpm]) else None
    meta["subtype"] = meta.apply(lab, axis=1)
    keep = meta[meta.subtype.notna()]
    with gzip.open(mpath, "rt", errors="replace") as fh:
        expr = pd.read_csv(fh, sep="\t", skiprows=start, nrows=end - start - 1, index_col=0,
                           usecols=["ID_REF"] + keep.index.tolist(), dtype={s: np.float32 for s in keep.index})
    expr.columns = [c.strip('"') for c in expr.columns]; expr.index = expr.index.astype(str).str.strip('"')
    if np.nanmax(expr.values) > 100:
        expr = np.log2(expr.clip(lower=1))
    with gzip.open(os.path.join(DL, "GPL570.annot.gz"), "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("ID\t"))
    stop = next((i for i, l in enumerate(lines) if l.startswith("!platform_table_end")), len(lines))
    ann = pd.read_csv(io.StringIO("\n".join(lines[hdr:stop])), sep="\t", dtype=str)
    sym = next(c for c in ann.columns if c.lower() == "gene symbol")
    ann = ann[["ID", sym]].dropna(); ann = ann[~ann[sym].str.contains("///")]
    p2s = dict(zip(ann.ID, ann[sym]))
    expr = expr[expr.index.isin(p2s)].copy()
    expr["_sym"] = expr.index.map(p2s); expr["_mean"] = expr.drop(columns="_sym").mean(axis=1)
    genes = expr.sort_values("_mean", ascending=False).drop_duplicates("_sym").set_index("_sym").drop(columns="_mean").T
    genes = genes.drop(columns=list(genes.columns[genes.isna().any()]))  # drop_missing_genes.py
    labels = keep.subtype.reindex(genes.index)
    print(f"HOVON: {genes.shape[0]} labelled samples, {genes.shape[1]} genes; classes {labels.value_counts().to_dict()}")
    return genes, labels


# ---------------- primary endpoint and HOVON image->gene (same code path as code/concept_bridge_v2.py)
AML4 = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]


def bal_acc(y, p, classes):
    return float(np.mean([np.mean(p[y == c] == c) for c in classes]))


def hovon_analyses(he, hl, comp_file, nnull=1000):
    genes = sorted(he.columns)  # HOVON and MILE share the same GPL570 genes after cleaning (20,847)
    gi = {g: i for i, g in enumerate(genes)}
    sets = [[gi[g] for g in CONCEPTS[c][1] if g in gi] for c in CN]
    ids = [s for s in he.index if hl.get(s) in AML4]
    ZH = zcols(rank_norm(he.loc[ids, genes].to_numpy(np.float32))); yH = np.array([hl[s] for s in ids])
    gscore = lambda Z, ss: np.stack([Z[:, s].mean(1) for s in ss], 1)
    cprof = lambda S, y, cl: zcols(np.stack([S[y == c].mean(0) for c in cl]))
    comp_all = pd.read_csv(comp_file)
    out = []
    for enc in ("dinobloom_b", "dinov2_b"):
        cp = comp_all[comp_all.backbone == enc].sort_values("patient")
        plab = cp.label.to_numpy(); img = zcols(np.sqrt(cp[CN].to_numpy(float)))
        icl = [IMG_OF[c] for c in AML4]; m4 = np.isin(plab, icl)
        zs = lambda P, y, Q, cl: np.array(cl)[corr_rows(P, Q).argmax(1)]
        # primary: gene -> image
        SH = gscore(ZH, sets)
        pred = zs(img[m4], plab[m4], cprof(SH, yH, AML4), icl); ba = bal_acc(plab[m4], pred, icl)
        r = np.random.RandomState(0); null = []
        for _ in range(nnull):
            rs = [r.choice(len(genes), len(s), replace=False) for s in sets]
            null.append(bal_acc(plab[m4], zs(img[m4], plab[m4], cprof(gscore(ZH, rs), yH, AML4), icl), icl))
        null = np.array(null)
        out.append(dict(analysis="PRIMARY gene->image (HOVON profiles)", encoder=enc, bal_acc=ba, null_mean=null.mean(),
                        null_p95=np.percentile(null, 95), p=(1 + np.sum(null >= ba)) / (nnull + 1)))
        # secondary: image -> gene in HOVON
        ip4 = zcols(np.stack([img[plab == c].mean(0) for c in icl]))
        pred = zs(SH, yH, ip4, AML4); ba = bal_acc(yH, pred, AML4)
        out.append(dict(analysis="image->gene (HOVON)", encoder=enc, bal_acc=ba, null_mean=np.nan, null_p95=np.nan, p=np.nan))
        print(out[-2]); print(out[-1])
    return pd.DataFrame(out), len(genes)


def run_beataml(comp_file):
    od = os.path.join(WORK, "beataml_out")
    subprocess.run([sys.executable, os.path.join(WORK, "beataml_eval.py"), DL, comp_file, od], check=True)
    return pd.read_csv(os.path.join(od, "beataml_results.csv"))


EXPECTED = [  # (analysis, encoder, metric, value as printed in manuscript v8, Tables 6 and 7; every value has 3 decimals)
    ("PRIMARY gene->image (HOVON profiles)", "dinobloom_b", "bal_acc", 0.317), ("PRIMARY gene->image (HOVON profiles)", "dinobloom_b", "p", 0.213),
    ("PRIMARY gene->image (HOVON profiles)", "dinobloom_b", "null_mean", 0.249), ("PRIMARY gene->image (HOVON profiles)", "dinobloom_b", "null_p95", 0.410),
    ("PRIMARY gene->image (HOVON profiles)", "dinov2_b", "bal_acc", 0.303), ("PRIMARY gene->image (HOVON profiles)", "dinov2_b", "null_mean", 0.248),
    ("PRIMARY gene->image (HOVON profiles)", "dinov2_b", "null_p95", 0.377),
    ("image->gene (HOVON)", "dinobloom_b", "bal_acc", 0.506), ("image->gene (HOVON)", "dinov2_b", "bal_acc", 0.497),
    ("BeatAML image->gene", "dinobloom_b", "bal_acc", 0.530), ("BeatAML image->gene", "dinobloom_b", "ci_lo", 0.425),
    ("BeatAML image->gene", "dinobloom_b", "ci_hi", 0.625), ("BeatAML image->gene", "dinobloom_b", "p", 0.005),
    ("BeatAML image->gene", "dinov2_b", "bal_acc", 0.531), ("BeatAML image->gene", "dinov2_b", "p_holm", 0.006),
    ("BeatAML gene->image", "dinobloom_b", "bal_acc", 0.473), ("BeatAML gene->image", "dinobloom_b", "p_holm", 0.028),
    ("BeatAML gene->image", "dinov2_b", "bal_acc", 0.414), ("BeatAML gene->image", "dinov2_b", "p_holm", 0.028),
    ("BeatAML textbook profiles", "none", "bal_acc", 0.390), ("BeatAML textbook profiles", "none", "p", 0.069),
]


def compare(hov, beat):
    m = {"image->gene": "BeatAML image->gene", "gene->image": "BeatAML gene->image", "textbook profiles": "BeatAML textbook profiles"}
    b = beat[beat.analysis.isin(m)].copy(); b["analysis"] = b.analysis.map(m)
    allr = pd.concat([hov, b], ignore_index=True)
    rows = []
    for a, e, k, v in EXPECTED:
        got = allr[(allr.analysis == a) & (allr.encoder == e)][k].iloc[0]
        # Compare the UNROUNDED rerun value with the printed value: it matches only if it rounds
        # to the printed value at the printed precision (3 decimals), i.e. |rerun - paper| <= 0.0005.
        # No intermediate rounding is done, so a double rounding cannot pass as agreement.
        got = float(got)
        rows.append(dict(analysis=a, encoder=e, metric=k, paper=f"{v:.3f}", rerun_full=repr(got),
                         abs_diff=f"{abs(got - v):.6f}",
                         result="MATCH" if abs(got - v) <= 0.0005 + 1e-12 else "DIFFERENT"))
    return pd.DataFrame(rows)
