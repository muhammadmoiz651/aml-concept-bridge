"""
target_prepare.py - TARGET-ALL-P2 RNA-seq: metadata, clinical labels, expression matrix (Step 7a).

The GDC download contains only UUID-named STAR count files, with no patient IDs and no
subtypes. This script fills the gap from the GDC API (open access, no login needed).

  --step fetch : 1) sample sheet  file_id -> patient (TARGET USI) + sample type
                 2) TARGET-ALL-P2 clinical supplement files (fusion status)
                 3) re-download count files that are missing or .partial
  --step build : expression matrix (log2 TPM+1, protein-coding) + one diagnostic sample per
                 patient + a report of every clinical column that mentions a subtype gene

  python code\\target_prepare.py --step fetch --counts_dir data\\target\\TARGET-ALL-P2 --out data\\target_meta
  python code\\target_prepare.py --step build --counts_dir data\\target\\TARGET-ALL-P2 --out data\\target_meta
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

API = "https://api.gdc.cancer.gov"
PROJECT = "TARGET-ALL-P2"
SUBTYPE_KEYS = ["etv6", "runx1", "tel", "aml1", "bcr", "abl", "tcf3", "e2a", "pbx1", "mll", "kmt2a",
                "11q23", "t(12;21)", "t(9;22)", "t(1;19)", "t(4;11)", "philadelphia", "ph+", "cell of origin",
                "hyperdiploid", "ploidy", "dna index", "subtype", "lineage"]
# GDC sample-type codes inside the barcode: 03/09 = primary (diagnosis), 04/40 = relapse
PRIMARY = {"Primary Blood Derived Cancer - Bone Marrow": 0, "Primary Blood Derived Cancer - Peripheral Blood": 1}


def gdc_post(endpoint, payload):
    import requests
    for attempt in range(5):
        try:
            r = requests.post(f"{API}/{endpoint}", json=payload, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # network hiccup -> retry
            print(f"  retry {attempt + 1}: {e}")
            time.sleep(5)
    sys.exit(f"GDC API failed for {endpoint}")


def download(file_id, dest):
    import requests
    for attempt in range(5):
        try:
            with requests.get(f"{API}/data/{file_id}", stream=True, timeout=300) as r:
                r.raise_for_status()
                tmp = dest + ".tmp"
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            os.replace(tmp, dest)
            return
        except Exception as e:
            print(f"  retry {attempt + 1} {file_id}: {e}")
            time.sleep(5)
    print(f"!! could not download {file_id}")


def flt(*clauses):
    return {"op": "and", "content": [{"op": "in", "content": {"field": f, "value": v}} for f, v in clauses]}


def step_fetch(a):
    os.makedirs(a.out, exist_ok=True)
    # 1) sample sheet for all open STAR-count files of the project
    fields = ["file_id", "file_name", "access", "analysis.workflow_type", "cases.submitter_id",
              "cases.samples.submitter_id", "cases.samples.sample_type", "cases.samples.tissue_type"]
    res = gdc_post("files", {
        "filters": flt(("cases.project.project_id", [PROJECT]),
                       ("data_type", ["Gene Expression Quantification"]),
                       ("analysis.workflow_type", ["STAR - Counts"]),
                       ("access", ["open"])),
        "fields": ",".join(fields), "format": "JSON", "size": 5000})
    rows = []
    for h in res["data"]["hits"]:
        for c in h.get("cases", []):
            for s in c.get("samples", []):
                rows.append(dict(file_id=h["file_id"], file_name=h["file_name"], patient=c["submitter_id"],
                                 sample=s.get("submitter_id"), sample_type=s.get("sample_type"),
                                 tissue_type=s.get("tissue_type")))
    ss = pd.DataFrame(rows)
    ss.to_csv(os.path.join(a.out, "sample_sheet.csv"), index=False)
    print(f"Sample sheet: {ss.file_id.nunique()} files, {ss.patient.nunique()} patients")
    print(ss.sample_type.value_counts().to_string())

    # 2) clinical supplement files (open)
    res = gdc_post("files", {
        "filters": flt(("cases.project.project_id", [PROJECT]), ("data_category", ["Clinical"]),
                       ("access", ["open"])),
        "fields": "file_id,file_name,data_type,data_format", "format": "JSON", "size": 200})
    clin = pd.DataFrame(res["data"]["hits"])
    print(f"\nClinical files on GDC: {len(clin)}")
    cdir = os.path.join(a.out, "clinical")
    os.makedirs(cdir, exist_ok=True)
    for _, r in clin.iterrows():
        dest = os.path.join(cdir, r.file_name)
        if not os.path.exists(dest):
            download(r.file_id, dest)
        print(f"  {r.file_name}  ({r.get('data_format', '')})")

    # 3) missing or partial count files
    have = {os.path.basename(p) for p in glob.glob(os.path.join(a.counts_dir, "*", "*.tsv"))}
    todo = ss.drop_duplicates("file_id")
    todo = todo[~todo.file_name.isin(have)]
    print(f"\nCount files missing locally: {len(todo)}")
    for _, r in todo.iterrows():
        d = os.path.join(a.counts_dir, r.file_id)
        os.makedirs(d, exist_ok=True)
        download(r.file_id, os.path.join(d, r.file_name))
    print("\nFetch done. Next: --step build")


def read_counts(path):
    df = pd.read_csv(path, sep="\t", comment="#")
    df = df[~df.gene_id.str.startswith("N_")]
    return df


def step_build(a):
    ss = pd.read_csv(os.path.join(a.out, "sample_sheet.csv"))
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(a.counts_dir, "*", "*.tsv"))}
    ss["path"] = ss.file_name.map(files)
    miss = ss.path.isna().sum()
    if miss:
        print(f"!! {miss} sample-sheet files not found locally (run --step fetch again)")
    ss = ss[ss.path.notna()].drop_duplicates("file_id")

    # one diagnostic (primary) sample per patient: bone marrow first, then peripheral blood
    ss["prio"] = ss.sample_type.map(PRIMARY)
    prim = ss[ss.prio.notna()].sort_values(["patient", "prio", "sample"])
    keep = prim.drop_duplicates("patient")
    print(f"Files {len(ss)} | patients {ss.patient.nunique()} | with a primary sample {keep.patient.nunique()}")
    print("Dropped sample types:", ss[ss.prio.isna()].sample_type.value_counts().to_dict())
    print(f"Patients with >1 primary file (kept one): {int((prim.groupby('patient').size() > 1).sum())}")

    # expression matrix: TPM, protein-coding, log2(TPM+1)
    first = read_counts(keep.path.iloc[0])
    pc = first.gene_type == "protein_coding"
    genes = first.loc[pc, ["gene_id", "gene_name"]].reset_index(drop=True)
    mat = np.zeros((len(keep), pc.sum()), dtype=np.float32)
    for i, p in enumerate(keep.path):
        d = read_counts(p)
        assert (d.gene_id.values == first.gene_id.values).all(), f"gene order differs in {p}"
        mat[i] = d.loc[pc.values, "tpm_unstranded"].to_numpy()
    expr = pd.DataFrame(np.log2(mat + 1), index=keep.patient.values, columns=genes.gene_id.values)
    expr.to_parquet(os.path.join(a.out, "expr_log2tpm_proteincoding.parquet")) if a.parquet else \
        expr.to_csv(os.path.join(a.out, "expr_log2tpm_proteincoding.csv.gz"))
    genes.to_csv(os.path.join(a.out, "genes.csv"), index=False)
    keep[["patient", "sample", "sample_type", "file_id", "file_name"]].to_csv(
        os.path.join(a.out, "patients_used.csv"), index=False)
    print(f"Expression matrix: {expr.shape[0]} patients x {expr.shape[1]} protein-coding genes "
          f"(log2 TPM+1, range {expr.values.min():.1f}..{expr.values.max():.1f})")

    # clinical: report every column that mentions a subtype gene, joined on TARGET USI
    cfiles = glob.glob(os.path.join(a.out, "clinical", "*.xls*")) + glob.glob(os.path.join(a.out, "clinical", "*.tsv"))
    if not cfiles:
        print("!! no clinical files found; run --step fetch")
        return
    lines, merged = [], []
    for cf in cfiles:
        try:
            sheets = pd.read_excel(cf, sheet_name=None) if cf.lower().endswith(("xlsx", "xls")) else {"tsv": pd.read_csv(cf, sep="\t")}
        except Exception as e:
            lines.append(f"{cf}: cannot read ({e})")
            continue
        for sh, df in sheets.items():
            usi = next((c for c in df.columns if "usi" in str(c).lower() or str(c).lower() in ("case_submitter_id", "submitter_id")), None)
            if usi is None:
                lines.append(f"{os.path.basename(cf)} [{sh}]: no patient-ID column, columns={list(df.columns)[:8]}")
                continue
            df = df.rename(columns={usi: "patient"})
            df["patient"] = df.patient.astype(str).str.strip()
            inter = df.patient.isin(expr.index).sum()
            lines.append(f"\n{os.path.basename(cf)} [{sh}]: {len(df)} rows, {inter} match RNA-seq patients")
            for c in df.columns:
                if any(k in str(c).lower() for k in SUBTYPE_KEYS):
                    vc = df.loc[df.patient.isin(expr.index), c].astype(str).value_counts().head(8).to_dict()
                    lines.append(f"   '{c}': {vc}")
            if inter:
                merged.append(df[df.patient.isin(expr.index)].assign(_source=os.path.basename(cf)))
    if merged:
        pd.concat(merged, ignore_index=True).to_csv(os.path.join(a.out, "clinical_rnaseq_patients.csv"), index=False)
    rep = "\n".join(lines)
    open(os.path.join(a.out, "clinical_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)
    print(f"\nSaved in {a.out}: expression matrix, genes.csv, patients_used.csv, clinical_rnaseq_patients.csv, "
          f"clinical_report.txt. Send clinical_report.txt for the label step.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["fetch", "build"])
    ap.add_argument("--counts_dir", required=True, help="folder that holds the <uuid>/<file>.tsv count files")
    ap.add_argument("--out", default="data/target_meta")
    ap.add_argument("--parquet", action="store_true", help="save matrix as parquet (needs pyarrow)")
    a = ap.parse_args()
    step_fetch(a) if a.step == "fetch" else step_build(a)
