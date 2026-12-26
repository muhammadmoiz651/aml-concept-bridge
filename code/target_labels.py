"""
target_labels.py - Step 7b: one subtype label per TARGET-ALL RNA-seq patient.

Reads data/target_meta/clinical_rnaseq_patients.csv (from target_prepare.py --step build) and
writes data/target_meta/labels.csv with a single row per patient.

Classes (same names are used for the MILE microarray cohort, so the two can be compared):
  ETV6-RUNX1, TCF3-PBX1, BCR-ABL1, KMT2A-r, High hyperdiploid, Other B-ALL, T-ALL
Patients whose subtype cannot be determined are labelled "Unknown" and excluded from training.

Rules, applied per patient (first match wins):
  1. Cell of Origin contains "T"                         -> T-ALL
  2. BCR ABL1 Status Positive  or subtype "BCR-ABL1"      -> BCR-ABL1
  3. MLL Status Positive       or subtype "MLL..."        -> KMT2A-r
  4. TCF3 PBX1 Status Positive or subtype "TCF3-PBX1"     -> TCF3-PBX1
  5. ETV6 RUNX1 Positive       or subtype "ETV6-RUNX1"    -> ETV6-RUNX1
  6. subtype mentions hyperdiploidy / trisomy 4+10, or DNA index >= 1.16 -> High hyperdiploid
  7. no fusion Positive and at least 3 of the 4 explicitly Negative (the Dicentric cohort
     has no TCF3-PBX1 column), or subtype "None of the above" -> Other B-ALL
  8. otherwise                                            -> Unknown
When a patient appears in several clinical files, values are taken from the file with the
highest priority (Discovery > Dicentric > Phase I > Validation > Xenografts).

  python code\\target_labels.py --meta data\\target_meta
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--meta", default="data/target_meta")
ap.add_argument("--heh_dna_index", type=float, default=1.16)
a = ap.parse_args()

df = pd.read_csv(os.path.join(a.meta, "clinical_rnaseq_patients.csv"), low_memory=False)
df.columns = [c.strip() for c in df.columns]
used = pd.read_csv(os.path.join(a.meta, "patients_used.csv"))

PRIO = ["Phase_II_Discovery", "Dicentric", "Phase_I_", "Phase_II_Validation", "Xenografts"]


def prio(src):
    for i, k in enumerate(PRIO):
        if k in src:
            return i
    return 99  # blast / supplement files carry no subtype columns


df["_prio"] = df["_source"].map(prio)
df = df[df._prio < 99].sort_values(["patient", "_prio"])
COLS = ["Cell of Origin", "ALL Molecular Subtype", "ETV6 RUNX1 Fusion Status", "MLL Status",
        "TCF3 PBX1 Status", "BCR ABL1 Status", "DNA Index"]
for c in COLS:
    if c not in df.columns:
        df[c] = np.nan


def first_valid(s):
    s = s.dropna().astype(str).str.strip()
    s = s[~s.str.lower().isin(["", "nan", "unknown", "not done", "n/a"])]
    return s.iloc[0] if len(s) else np.nan


pat = df.groupby("patient")[COLS].agg(first_valid)
pat["sources"] = df.groupby("patient")["_source"].agg(lambda s: ";".join(sorted(set(s))))


def label(r):
    pos = lambda c: str(r[c]).lower().startswith("pos")
    neg = lambda c: str(r[c]).lower().startswith("neg")
    sub = str(r["ALL Molecular Subtype"]).lower()
    coo = str(r["Cell of Origin"]).lower()
    if "t cell" in coo or coo.startswith("t-") or coo == "t":
        return "T-ALL"
    if pos("BCR ABL1 Status") or "bcr-abl" in sub:
        return "BCR-ABL1"
    if pos("MLL Status") or "mll" in sub or "kmt2a" in sub:
        return "KMT2A-r"
    if pos("TCF3 PBX1 Status") or "tcf3" in sub:
        return "TCF3-PBX1"
    if pos("ETV6 RUNX1 Fusion Status") or "etv6" in sub:
        return "ETV6-RUNX1"
    try:
        dna = float(r["DNA Index"])
    except (TypeError, ValueError):
        dna = np.nan
    if "hyperdiploid" in sub or "trisomy" in sub or (not np.isnan(dna) and dna >= a.heh_dna_index):
        return "High hyperdiploid"
    fus = ["BCR ABL1 Status", "MLL Status", "TCF3 PBX1 Status", "ETV6 RUNX1 Fusion Status"]
    if "none of" in sub or sum(neg(c) for c in fus) >= 3:
        return "Other B-ALL"
    return "Unknown"


pat["subtype"] = pat.apply(label, axis=1)
out = used[["patient"]].merge(pat.reset_index(), on="patient", how="left")
out["subtype"] = out.subtype.fillna("Unknown (no clinical row)")
out.to_csv(os.path.join(a.meta, "labels.csv"), index=False)

print(f"RNA-seq patients: {len(out)}")
print(out.subtype.value_counts().to_string())
b = out[~out.subtype.str.startswith("Unknown") & (out.subtype != "T-ALL")]
print(f"\nB-ALL patients with a known subtype: {len(b)}")
print("Per source file (first listed):")
print(out.assign(src=out.sources.fillna("none").str.split(";").str[0]).groupby(["src", "subtype"]).size()
      .unstack(fill_value=0).to_string())
print(f"\nSaved {a.meta}/labels.csv")
