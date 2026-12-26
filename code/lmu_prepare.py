"""
lmu_prepare.py - manifest for AML-Cytomorphology_LMU (Matek et al. 2019, TCIA, 18,365 single-cell images in 15
cell-type folders). Used only to train cell-type concept detectors (no genetic labels).

Output: <out>/lmu_manifest.csv with columns path (relative to --root), subject, label
        (subject = file stem; the release has no patient IDs).

  python code\\lmu_prepare.py --root "data\\AML-Cytomorphology_LMU" --out data\\lmu_meta
"""
import argparse
import os

import pandas as pd

KNOWN = {"BAS", "EBO", "EOS", "KSC", "LYA", "LYT", "MMZ", "MOB", "MON", "MYB", "MYO", "NGB", "NGS", "PMB", "PMO"}
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="data/lmu_meta")
a = ap.parse_args()

rows = []
for dp, _, fs in os.walk(a.root):
    lab = os.path.basename(dp).upper()
    if lab not in KNOWN:
        continue
    for f in fs:
        if f.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".bmp")):
            rel = os.path.relpath(os.path.join(dp, f), a.root).replace("\\", "/")
            rows.append(dict(path=rel, subject=os.path.splitext(f)[0], label=lab))
m = pd.DataFrame(rows)
if m.empty:
    raise SystemExit(f"No images in class folders {sorted(KNOWN)} under {a.root} - check --root")
os.makedirs(a.out, exist_ok=True)
m.to_csv(os.path.join(a.out, "lmu_manifest.csv"), index=False)
print(m.label.value_counts().to_string())
print(f"\n{len(m)} images, {m.label.nunique()} classes -> {a.out}/lmu_manifest.csv")
