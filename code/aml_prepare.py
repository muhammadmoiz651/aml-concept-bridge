"""
aml_prepare.py - Step 10 (Track B): manifest, checksum check and patient splits for
AML-Cytomorphology_MLL_Helmholtz (TCIA, 189 patients, single-cell TIFF images).

Expected layout (as downloaded from TCIA):
  <root>/data/<CLASS>/<PATIENT>/<image>.tif      CLASS in CBFB_MYH11, NPM1, PML_RARA, RUNX1_RUNX1T1, control
  <root>/AML-Cytomorphology_MLL_Helmholtz_v1.sums  (optional, used to verify files)

Outputs (in --out):
  aml_manifest.csv   path (relative to root), subject, label (class name), label_id
  aml_patients.csv   one row per patient with class and number of cells
  aml_splits.csv     repeat x fold x subject -> role (train/val/test), 5 repeats x 5 folds,
                     stratified by class; every patient tested once per repeat
  checksum_report.txt (if a .sums file is found)

  python code\\aml_prepare.py --root "C:\\Users\\uog\\Downloads\\PKG - AML-Cytomorphology_MLL_Helmholtz_v1" --out data\\aml_meta
  add --verify to check every file against the .sums list (slow: reads all ~13 GB)
"""
import argparse
import glob
import hashlib
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASSES = ["control", "RUNX1_RUNX1T1", "PML_RARA", "CBFB_MYH11", "NPM1"]

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="folder that contains data\\ and the .sums file")
ap.add_argument("--out", default="data/aml_meta")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--val_frac", type=float, default=0.15)
ap.add_argument("--verify", action="store_true", help="md5-check every file listed in the .sums file")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ------------------------------------------------------------------ manifest
data_dir = os.path.join(a.root, "data")
rows = []
for cls in sorted(os.listdir(data_dir)):
    cdir = os.path.join(data_dir, cls)
    if not os.path.isdir(cdir):
        continue
    for dp, _, files in os.walk(cdir):
        for fn in files:
            if not fn.lower().endswith((".tif", ".tiff")):
                continue
            rel = os.path.relpath(os.path.join(dp, fn), a.root)
            parts = rel.replace("\\", "/").split("/")  # data/CLASS/PATIENT/file
            subject = parts[2] if len(parts) >= 4 else re.split(r"[_\-]", fn)[0]
            rows.append(dict(path=rel, subject=f"{cls}/{subject}", label=cls))
man = pd.DataFrame(rows)
unknown = sorted(set(man.label) - set(CLASSES))
if unknown:
    print(f"!! unexpected class folders: {unknown}")
man["label_id"] = man.label.map({c: i for i, c in enumerate(CLASSES)})
man.to_csv(os.path.join(a.out, "aml_manifest.csv"), index=False)

pat = man.groupby("subject").agg(label=("label", "first"), n_cells=("path", "size")).reset_index()
pat.to_csv(os.path.join(a.out, "aml_patients.csv"), index=False)
print(f"Images: {len(man):,} | patients: {len(pat)}  (expected ~81,214 images, 189 patients)")
print(pat.groupby("label").agg(patients=("subject", "size"), cells=("n_cells", "sum"),
                               min_cells=("n_cells", "min"), max_cells=("n_cells", "max")).to_string())

# ------------------------------------------------------------------ checksums
sums = glob.glob(os.path.join(a.root, "*.sums"))
if sums:
    listed = {}
    with open(sums[0], errors="replace") as fh:
        for line in fh:
            m = re.search(r"\b([0-9a-fA-F]{32})\b", line)
            tif = re.search(r"([^\s\"']+\.tiff?)", line, re.IGNORECASE)
            if m and tif:
                listed[tif.group(1).replace("\\", "/").split("data/")[-1]] = m.group(1).lower()
    have = {p.replace("\\", "/").split("data/")[-1] for p in man.path}
    missing = sorted(set(listed) - have)
    lines = [f".sums file: {os.path.basename(sums[0])}", f"files listed: {len(listed):,}",
             f"files on disk: {len(have):,}", f"missing on disk: {len(missing):,}"]
    lines += [f"  {m}" for m in missing[:20]]
    if a.verify:
        bad = 0
        for p in man.path:
            key = p.replace("\\", "/").split("data/")[-1]
            if key in listed:
                with open(os.path.join(a.root, p), "rb") as fh:
                    if hashlib.md5(fh.read()).hexdigest() != listed[key]:
                        bad += 1
        lines.append(f"md5 mismatches: {bad}")
    rep = "\n".join(lines)
    open(os.path.join(a.out, "checksum_report.txt"), "w").write(rep + "\n")
    print("\n" + rep)
    if not listed:
        print("(could not parse the .sums format - send its first 5 lines)")
else:
    print("\nNo .sums file found next to data\\ - skipping checksum check")

# ------------------------------------------------------------------ splits (patient level)
ids, y = pat.subject.to_numpy(), pat.label.to_numpy()
split_rows = []
for r in range(a.repeats):
    skf = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=3000 + r)
    for f, (tr, te) in enumerate(skf.split(ids, y)):
        tr_ids, va_ids = train_test_split(ids[tr], test_size=a.val_frac, stratify=y[tr],
                                          random_state=4000 + 10 * r + f)
        for role, ss in (("train", tr_ids), ("val", va_ids), ("test", ids[te])):
            for s in ss:
                split_rows.append(dict(repeat=r, fold=f, subject=s, group=s, role=role))
sp = pd.DataFrame(split_rows).merge(pat[["subject", "label"]], on="subject")
for (r, f), g in sp.groupby(["repeat", "fold"]):
    assert g.subject.is_unique
sp.to_csv(os.path.join(a.out, "aml_splits.csv"), index=False)
print(f"\nSplits: {a.repeats} x {a.folds} folds -> {a.out}\\aml_splits.csv")
print(sp[(sp.repeat == 0) & (sp.fold == 0)].groupby(["role", "label"]).size().unstack(fill_value=0).to_string())
