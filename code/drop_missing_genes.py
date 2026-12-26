"""Write data/hovon_clean: HOVON expression without genes that have missing values (GAPDH, 2 samples)."""
import os, shutil
import pandas as pd

src, dst = "data/hovon", "data/hovon_clean"
os.makedirs(dst, exist_ok=True)
e = pd.read_csv(os.path.join(src, "hovon_expr_symbols.csv.gz"), index_col=0)
bad = list(e.columns[e.isna().any()])
print("dropped:", bad)
e.drop(columns=bad).to_csv(os.path.join(dst, "hovon_expr_symbols.csv.gz"))
shutil.copy(os.path.join(src, "hovon_labels.csv"), dst)
