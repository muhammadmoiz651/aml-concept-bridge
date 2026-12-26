"""
hovon_prepare.py - second, independent AML gene-expression cohort for Track B (GEO GSE14468,
HOVON/SAKK, Affymetrix HG-U133 Plus 2.0 - the same platform as MILE).

Adds NPM1-mutated AML, the one AML-Hehr subtype that MILE does not label, and replicates the
three fusion subtypes in a cohort independent of MILE.

Label rules (per sample, from the GEO characteristics):
  t(8;21) positive              -> RUNX1-RUNX1T1
  inv(16)/t(16;16) positive     -> CBFB-MYH11
  t(15;17) positive             -> PML-RARA
  NPM1 mutated, none of above   -> NPM1
  otherwise                     -> dropped
The script prints every characteristics key it finds; if the rules match nothing it stops and
asks for that list.

Outputs data/hovon/hovon_expr_symbols.csv.gz and hovon_labels.csv (same format as MILE).
Reuses the GPL570 annotation already downloaded to data/mile.

  python code\\hovon_prepare.py --out data\\hovon --annot_file data\\mile\\GPL570.annot.gz
"""
import argparse
import gzip
import io
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

URLS = ["https://ftp.ncbi.nlm.nih.gov/geo/series/GSE14nnn/GSE14468/matrix/GSE14468_series_matrix.txt.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE14nnn/GSE14468/matrix/GSE14468-GPL570_series_matrix.txt.gz"]
POS = {"1", "yes", "y", "pos", "positive", "mut", "mutated", "mutant", "+", "true", "present"}


def fetch(urls, dest):
    if os.path.exists(dest):
        return
    import requests
    for u in urls:
        try:
            print(f"Downloading {u}")
            with requests.get(u, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest + ".tmp", "wb") as fh:
                    for chunk in r.iter_content(1 << 22):
                        fh.write(chunk)
            os.replace(dest + ".tmp", dest)
            return
        except Exception as e:
            print(f"  failed: {e}")
    sys.exit("Could not download GSE14468 series matrix")


def positive(v):
    v = str(v).strip().lower()
    return v in POS or v.startswith("pos") or v.startswith("mut")


def find_key(keys, *patterns):
    for k in keys:
        if any(re.search(p, k) for p in patterns):
            return k
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/hovon")
    ap.add_argument("--annot_file", default="data/mile/GPL570.annot.gz")
    ap.add_argument("--matrix_file")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mpath = a.matrix_file or os.path.join(a.out, "GSE14468_series_matrix.txt.gz")
    if not a.matrix_file:
        fetch(URLS, mpath)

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
                end = i
                break
    meta = [{} for _ in gsm]
    for row in chars:
        for j, cell in enumerate(row):
            if ":" in cell:
                k, v = cell.split(":", 1)
                meta[j][k.strip().lower()] = v.strip()
    meta = pd.DataFrame(meta, index=gsm)
    print(f"Samples: {len(gsm)}; characteristics keys:")
    for k in meta.columns:
        vc = Counter(meta[k].dropna().astype(str).str.lower())
        print(f"  {k!r}: {dict(vc.most_common(5))}")

    keys = list(meta.columns)
    kkar = find_key(keys, r"^karyotype$", r"karyotype", r"cytogenetic")
    knpm = find_key(keys, r"^npm1$", r"npm1")
    k821 = find_key(keys, r"t\(8;21\)", r"8;21")
    k16 = find_key(keys, r"inv\(16\)", r"inv16", r"16;16")
    k1517 = find_key(keys, r"t\(15;17\)", r"15;17")
    if kkar is not None:
        print(f"\nAll '{kkar}' values:\n" + meta[kkar].astype(str).str.lower().value_counts().to_string())
    print(f"\nUsing keys: karyotype={kkar!r} t(8;21)={k821!r} inv(16)={k16!r} t(15;17)={k1517!r} NPM1={knpm!r}")
    if knpm is None or (kkar is None and not all([k821, k16, k1517])):
        sys.exit("Could not find the NPM1 key and the fusion information - send the key list printed above.")

    def fusion(r):
        """Fusion class from separate 0/1 keys or from a single karyotype text."""
        if kkar is not None:
            k = str(r[kkar]).lower().replace(" ", "")
            if "8;21" in k:
                return "RUNX1-RUNX1T1"
            if "15;17" in k:
                return "PML-RARA"
            if "inv(16)" in k or "idt(16)" in k or "16;16" in k or k in ("inv16", "idt16"):
                return "CBFB-MYH11"
            return None
        if positive(r[k821]):
            return "RUNX1-RUNX1T1"
        if positive(r[k16]):
            return "CBFB-MYH11"
        if positive(r[k1517]):
            return "PML-RARA"
        return None

    def lab(r):
        f = fusion(r)
        if f is not None:
            return f
        if positive(r[knpm]):
            return "NPM1"
        return None

    meta["subtype"] = meta.apply(lab, axis=1)
    keep = meta[meta.subtype.notna()]
    print("\nLabelled samples:\n" + keep.subtype.value_counts().to_string())

    with gzip.open(mpath, "rt", errors="replace") as fh:
        expr = pd.read_csv(fh, sep="\t", skiprows=start, nrows=end - start - 1, index_col=0,
                           usecols=["ID_REF"] + keep.index.tolist(),
                           dtype={s: np.float32 for s in keep.index})
    expr.columns = [c.strip('"') for c in expr.columns]
    expr.index = expr.index.astype(str).str.strip('"')
    if np.nanmax(expr.values) > 100:
        expr = np.log2(expr.clip(lower=1))
        print("Values looked linear; applied log2")

    with open(a.annot_file, "rb") as fh:
        is_gz = fh.read(2) == b"\x1f\x8b"
    with (gzip.open if is_gz else open)(a.annot_file, "rt", errors="replace") as fh:
        lines = fh.read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("ID\t"))
    stop = next((i for i, l in enumerate(lines) if l.startswith("!platform_table_end")), len(lines))
    ann = pd.read_csv(io.StringIO("\n".join(lines[hdr:stop])), sep="\t", dtype=str)
    sym = next(c for c in ann.columns if c.lower() == "gene symbol")
    ann = ann[["ID", sym]].dropna()
    ann = ann[~ann[sym].str.contains("///")]
    p2s = dict(zip(ann.ID, ann[sym]))
    expr = expr[expr.index.isin(p2s)]
    expr["_sym"] = expr.index.map(p2s)
    expr["_mean"] = expr.drop(columns="_sym").mean(axis=1)
    genes = expr.sort_values("_mean", ascending=False).drop_duplicates("_sym").set_index("_sym").drop(columns="_mean").T
    genes.index.name = "sample"
    genes.to_csv(os.path.join(a.out, "hovon_expr_symbols.csv.gz"))
    keep.reset_index(names="sample")[["sample", "subtype"]].to_csv(os.path.join(a.out, "hovon_labels.csv"), index=False)
    print(f"Gene matrix: {genes.shape[0]} samples x {genes.shape[1]} symbols -> {a.out}")


if __name__ == "__main__":
    main()
