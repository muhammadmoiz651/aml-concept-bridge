"""Export the provenance that exists only on the analysis machine (added in v9, 1 January 2027).

Run once on the Ubuntu VM, from ~/leukemia_rev with the project environment active:
    python code/export_vm_provenance.py
It reads files and writes a folder provenance_vm/ and a zip provenance_vm.zip next to it. It changes nothing else.

Written:
  lmu_detector_folds_<backbone>.csv  every LMU cell used by the concept detector, in the order the scripts read it,
                                     with its concept label and its fold in the two cross-validations:
                                     fold_cv_rs0  = StratifiedKFold(5, shuffle=True, random_state=0) on all cells
                                                    (concept_bridge_v2.py, grid search over C; reported 5-fold CV)
                                     fold_outer_rs1 = StratifiedKFold(5, shuffle=True, random_state=1)
                                                    (tierB_audit.py, nested CV outer folds)
                                     The LMU release has no donor identifiers, so these are cell-level folds.
  amlhehr_cells_<backbone>.csv       the AML-Hehr cell index behind the patient compositions
  file_checksums.csv                 SHA-256 and size of every data, feature and weight file used
  environment.txt                    Python, platform, GPU, torch and the full pip freeze
"""
import hashlib, os, platform, subprocess, sys, zipfile
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = os.getcwd(); OUT = os.path.join(ROOT, "provenance_vm"); os.makedirs(OUT, exist_ok=True)
LMU_CLASSES = {"blast": ["MYO", "MOB"], "promyelocyte": ["PMO", "PMB"], "myelocyte": ["MYB", "MMZ"], "neutrophil": ["NGS", "NGB"],
               "monocyte": ["MON"], "eosinophil": ["EOS"], "basophil": ["BAS"], "lymphocyte": ["LYT", "LYA"], "erythroblast": ["EBO"]}
CN = list(LMU_CLASSES); c_of = {k: c for c, ks in LMU_CLASSES.items() for k in ks}

for bb in ["dinobloom_b", "dinov2_b"]:
    f = os.path.join(ROOT, "features_lmu", bb, "index.csv")
    if not os.path.exists(f):
        print("missing", f); continue
    il = pd.read_csv(f)
    keep = il.label.isin(c_of).to_numpy()
    d = il[keep].copy().reset_index().rename(columns={"index": "row_in_index_csv"})
    yl = d.label.map(c_of).map(CN.index).to_numpy()
    d["concept"] = d.label.map(c_of)
    for name, rs in (("fold_cv_rs0", 0), ("fold_outer_rs1", 1)):
        fold = np.empty(len(d), int)
        for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rs).split(np.zeros(len(d)), yl)):
            fold[te] = k
        d[name] = fold
    d.to_csv(os.path.join(OUT, f"lmu_detector_folds_{bb}.csv"), index=False)
    print(bb, "LMU cells used", len(d), "| per concept", d.concept.value_counts().reindex(CN).tolist())
    fa = os.path.join(ROOT, "features_aml", bb, "index.csv")
    if os.path.exists(fa):
        pd.read_csv(fa).to_csv(os.path.join(OUT, f"amlhehr_cells_{bb}.csv"), index=False)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
rows = []
for top in ["data", "features_lmu", "features_aml", "weights"]:
    base = os.path.join(ROOT, top)
    for dp, _, fs in os.walk(base):
        for fn in sorted(fs):
            p = os.path.join(dp, fn)
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
                continue  # image files are covered by the public releases; only data tables, features and weights are hashed
            try:
                rows.append(dict(path=os.path.relpath(p, ROOT), bytes=os.path.getsize(p), sha256=sha(p)))
            except OSError as ex:
                rows.append(dict(path=os.path.relpath(p, ROOT), bytes=-1, sha256=f"unreadable: {ex}"))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "file_checksums.csv"), index=False)
print("files hashed", len(rows))

env = [f"python {sys.version}", f"platform {platform.platform()}"]
try:
    import torch
    env += [f"torch {torch.__version__}", f"cuda {torch.version.cuda}",
            f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}"]
except Exception as ex:
    env.append(f"torch not importable: {ex}")
for cmd in (["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], [sys.executable, "-m", "pip", "freeze"]):
    try:
        env.append("$ " + " ".join(cmd)); env.append(subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout)
    except Exception as ex:
        env.append(f"failed: {ex}")
hub = os.path.expanduser("~/.cache/torch/hub")
env.append("torch hub cache: " + (" ".join(sorted(os.listdir(hub))) if os.path.isdir(hub) else "not found"))
open(os.path.join(OUT, "environment.txt"), "w").write("\n".join(env))

with zipfile.ZipFile(os.path.join(ROOT, "provenance_vm.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for fn in sorted(os.listdir(OUT)):
        z.write(os.path.join(OUT, fn), os.path.join("provenance_vm", fn))
print("written", os.path.join(ROOT, "provenance_vm.zip"))
