"""Case-level trace of the HOVON textbook-profile results of Tables 8 and 9 (added in v9, 1 January 2027).

tierA_audit.py and reviewer_checks_v2.py report the textbook balanced accuracy for HOVON but do not save the
per-sample assignments. This script rebuilds HOVON from the public GEO files with the same preparation as the
independent-rerun notebook (kit_core.py: hovon_prepare + drop_missing_genes, 20,847 genes), scores the nine
concepts as audit_common.py does, assigns each sample to the best-correlated textbook profile, and writes the
case-level file and confusion matrix for HOVON with four classes and with the three fusions.
MILE textbook results are not traced here: they need the MILE files prepared on the analysis machine.

usage (from the package root): KIT_WORK=<folder for downloads> python code/hovon_textbook_trace.py <out_dir>
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_core
from audit_common import CN, MARKERS, zcols, rank_norm, concept_scores, textbook_profile, assign, metrics

od = sys.argv[1]; os.makedirs(od, exist_ok=True)
he, hl = kit_core.prepare_hovon()
genes = sorted(he.columns); gi = {g: i for i, g in enumerate(genes)}; mi = [gi[g] for g in MARKERS]
AML4 = ["NPM1", "RUNX1-RUNX1T1", "CBFB-MYH11", "PML-RARA"]
ids = np.array([s for s in he.index if hl.get(s) in AML4])
R = rank_norm(he.loc[ids, genes].to_numpy(np.float32))[:, mi]
y_all = np.array([hl[s] for s in ids])
rows = []
for task, classes in (("HOVON4", AML4), ("HOVON3", AML4[1:])):
    m = np.isin(y_all, classes); y = y_all[m]
    S = concept_scores(zcols(R[m]))
    C, p = assign(S, textbook_profile(classes), classes)
    tot, _ = metrics(y, p, classes)
    cl = pd.DataFrame(C, columns=[f"corr_{k}" for k in classes]); cl.insert(0, "predicted", p); cl.insert(0, "true", y); cl.insert(0, "sample", ids[m])
    cl.to_csv(f"{od}/case_level_textbook_{task}.csv", index=False)
    pd.DataFrame(confusion_matrix(y, p, labels=classes), classes, classes).to_csv(f"{od}/confusion_textbook_{task}.csv")
    rows.append(dict(task=task, **tot))
out = pd.DataFrame(rows); out.to_csv(f"{od}/summary_textbook_HOVON.csv", index=False); print(out.to_string(index=False))
