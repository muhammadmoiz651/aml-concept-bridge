"""
mile_prepare.py - Step 7c: MILE study (GEO GSE13159, Affymetrix HG-U133 Plus 2.0) as a large
open molecular cohort with leukemia subtype labels.

Downloads (once) the GEO series matrix and the GPL570 probe annotation, keeps ALL and AML
samples, maps class names to the same labels used for TARGET, collapses probes to gene
symbols (the probe with the highest mean expression per gene) and saves:

  data/mile/mile_expr_symbols.csv.gz   samples x gene symbols (log2 scale)
  data/mile/mile_labels.csv            sample, mile_class, subtype, cohort (ALL / AML)

Label mapping (MILE class -> subtype):
  ALL with t(12;21)                 -> ETV6-RUNX1
  ALL with t(1;19)                  -> TCF3-PBX1
  c-ALL/pre-B-ALL with t(9;22)      -> BCR-ABL1
  c-ALL/pre-B-ALL without t(9;22)   -> Other B-ALL
  Pro-B-ALL with t(11q23)/MLL       -> KMT2A-r
  ALL with hyperdiploid karyotype   -> High hyperdiploid
  T-ALL                             -> T-ALL
  AML with t(8;21)                  -> RUNX1-RUNX1T1   (Track B)
  AML with t(15;17)                 -> PML-RARA        (Track B)
  AML with inv(16)/t(16;16)         -> CBFB-MYH11      (Track B)
  Non-leukemia and healthy bone marrow -> Normal BM   (gene-side "HEM" anchor for Track A)
  everything else (mature B-ALL, other AML, CLL, CML, MDS, non-leukemia) -> dropped

  python code\\mile_prepare.py --out data\\mile
"""
import argparse
import gzip
import io
import os
import re
import sys

import numpy as np
import pandas as pd

MATRIX_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/GSE13159/matrix/GSE13159_series_matrix.txt.gz"
ANNOT_URLS = ["https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz",
              # fallback: platform data table as plain SOFT text (no samples, a few tens of MB)
              "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570&targ=self&form=text&view=data"]

RULES = [  # order matters: "without t(9;22)" before "t(9;22)"
    (r"t\(12;21\)", "ETV6-RUNX1", "ALL"),
    (r"t\(1;19\)", "TCF3-PBX1", "ALL"),
    (r"without t\(9;22\)", "Other B-ALL", "ALL"),
    (r"all.*t\(9;22\)", "BCR-ABL1", "ALL"),
    (r"pro-b-all.*(11q23|mll)", "KMT2A-r", "ALL"),
    (r"hyperdiploid", "High hyperdiploid", "ALL"),
    (r"\bt-all\b", "T-ALL", "ALL"),
    (r"aml.*t\(8;21\)", "RUNX1-RUNX1T1", "AML"),
    (r"aml.*t\(15;17\)", "PML-RARA", "AML"),
    (r"aml.*inv\(16\)", "CBFB-MYH11", "AML"),
    (r"non-leuk|healthy", "Normal BM", "NORMAL"),
]


def fetch(url, dest):
    if os.path.exists(dest):
        return True
    import requests
    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        tot = 0
        with open(dest + ".tmp", "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
                tot += len(chunk)
                print(f"\r  {tot / 1e6:.0f} MB", end="", flush=True)
    os.replace(dest + ".tmp", dest)
    print()
    return True


def fetch_any(urls, dest):
    for u in urls:
        try:
            if fetch(u, dest):
                return
        except Exception as e:
            print(f"  failed ({e}); trying next source")
    sys.exit("Could not download the GPL570 annotation. Download it manually from GEO (GPL570) "
             "and pass --annot_file")


def map_class(txt):
    t = txt.lower()
    if "mature b-all" in t:
        return None, None
    for pat, lab, coh in RULES:
        if re.search(pat, t):
            return lab, coh
    return None, None


def read_matrix(path):
    meta, start, end = {}, None, None
    with gzip.open(path, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") or line.startswith("!Sample_source_name_ch1"):
                meta.setdefault("char", []).append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                start = i + 1
            elif line.startswith("!series_matrix_table_end"):
                end = i
                break
    if start is None:
        sys.exit("series matrix table not found")
    gsm = meta["gsm"]
    # the class text can sit in any characteristics/source line: take the one that maps for most samples
    texts = [" | ".join(col) for col in zip(*meta["char"])]
    return gsm, texts, start, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mile")
    ap.add_argument("--matrix_file", help="use a local series matrix instead of downloading")
    ap.add_argument("--annot_file", help="use a local GPL570.annot.gz instead of downloading")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mpath = a.matrix_file or os.path.join(a.out, "GSE13159_series_matrix.txt.gz")
    apath = a.annot_file or os.path.join(a.out, "GPL570.annot.gz")
    if not a.matrix_file:
        fetch(MATRIX_URL, mpath)
    if not a.annot_file:
        fetch_any(ANNOT_URLS, apath)

    gsm, texts, start, end = read_matrix(mpath)
    lab = pd.DataFrame(dict(sample=gsm, mile_class=texts))
    lab[["subtype", "cohort"]] = lab.mile_class.apply(lambda t: pd.Series(map_class(t)))
    print(f"Samples in series: {len(lab)}")
    keep = lab[lab.subtype.notna()].reset_index(drop=True)
    print(keep.groupby(["cohort", "subtype"]).size().to_string())
    unmapped = lab[lab.subtype.isna()].mile_class.str.slice(0, 80).value_counts().head(12)
    print("\nDropped classes (top):\n" + unmapped.to_string())

    # expression for kept samples only (float32 to save memory)
    with gzip.open(mpath, "rt", errors="replace") as fh:
        expr = pd.read_csv(fh, sep="\t", skiprows=start, nrows=end - start - 1, index_col=0,
                           usecols=["ID_REF"] + keep["sample"].tolist(),
                           dtype={s: np.float32 for s in keep["sample"]})
    expr.columns = [c.strip('"') for c in expr.columns]
    expr.index = expr.index.astype(str).str.strip('"')
    mx = np.nanmax(expr.values)
    if mx > 100:  # MAS5-style linear values -> log2
        expr = np.log2(expr.clip(lower=1))
        print(f"Values looked linear (max {mx:.0f}); applied log2")
    print(f"Probe matrix: {expr.shape}")

    # probe -> gene symbol
    with open(apath, "rb") as fh:
        is_gz = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(apath, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("ID\t"))
    stop = next((i for i, l in enumerate(lines) if l.startswith("!platform_table_end")), len(lines))
    ann = pd.read_csv(io.StringIO("\n".join(lines[hdr:stop])), sep="\t", dtype=str)
    sym_col = next((c for c in ann.columns if c.lower() == "gene symbol"), None)
    if sym_col is None:
        sys.exit(f"No 'Gene symbol' column in annotation; columns: {list(ann.columns)[:12]}")
    ann = ann[["ID", sym_col]].dropna()
    ann = ann[~ann[sym_col].str.contains("///")]  # drop ambiguous probes
    p2s = dict(zip(ann.ID, ann[sym_col]))
    expr = expr[expr.index.isin(p2s)]
    expr["_sym"] = expr.index.map(p2s)
    expr["_mean"] = expr.drop(columns="_sym").mean(axis=1)
    best = expr.sort_values("_mean", ascending=False).drop_duplicates("_sym")
    genes = best.set_index("_sym").drop(columns="_mean").T  # samples x symbols
    genes.index.name = "sample"
    genes.to_csv(os.path.join(a.out, "mile_expr_symbols.csv.gz"))
    keep.to_csv(os.path.join(a.out, "mile_labels.csv"), index=False)
    print(f"Gene matrix: {genes.shape[0]} samples x {genes.shape[1]} gene symbols -> {a.out}")


if __name__ == "__main__":
    main()
