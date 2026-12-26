"""
audit_dataset.py - sanity checks for the C-NMC + TARGET-ALL leukemia project.

Run on the VM (conda env with pandas, numpy, pillow, openpyxl):

  python audit_dataset.py --cnmc_root "C:/path/to/C-NMC_Leukemia" --out audit_report
  python audit_dataset.py --cnmc_root ... --splits_csv my_folds.csv --split_col fold --path_col image_path
  python audit_dataset.py --target_expr expr.csv --target_clin clinical.xlsx --target_labels my_labels.csv

Every section is optional; give only what you have. Output: printed report +
CSV files in --out (per-subject table, duplicate list, leakage list).
Nothing is modified on disk.
"""
import argparse
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd

IMG_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
UID_RE = re.compile(r"UID_(H?\d+)_\d+_\d+_(all|hem)", re.IGNORECASE)


def hr(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def md5(path, block=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- C-NMC
def load_prelim_maps(root):
    """Find the preliminary-test label CSV(s): new_names -> (original name, label)."""
    maps = {}
    for dp, _, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith(".csv"):
                continue
            try:
                df = pd.read_csv(os.path.join(dp, fn))
            except Exception:
                continue
            cols = {c.lower(): c for c in df.columns}
            if "new_names" in cols and "patient_id" in cols:
                lab = cols.get("labels") or cols.get("label")
                for _, r in df.iterrows():
                    maps[str(r[cols["new_names"]]).strip()] = (
                        str(r[cols["patient_id"]]).strip(),
                        None if lab is None else int(r[lab]),
                    )
                print(f"  label map: {os.path.join(dp, fn)}  ({len(df)} rows)")
    return maps


def scan_cnmc(root, do_hash, check_size):
    hr("C-NMC: scanning " + root)
    prelim = load_prelim_maps(root)
    rows = []
    for dp, _, files in os.walk(root):
        for fn in files:
            if not fn.lower().endswith(IMG_EXT):
                continue
            path = os.path.join(dp, fn)
            rel = os.path.relpath(path, root)
            orig, label, source = fn, None, "filename"
            m = UID_RE.search(fn)
            in_final = "final" in rel.lower()
            if not m and fn in prelim and not in_final:
                orig, label = prelim[fn]
                source = "prelim_csv"
                m = UID_RE.search(orig)
            subject = None
            if m:
                subject = "UID_" + m.group(1).upper()
                if label is None:
                    label = 1 if m.group(2).lower() == "all" else 0
            top = rel.split(os.sep)[0]
            d = os.path.dirname(rel)
            if os.path.basename(d).lower() in ("all", "hem"):
                d = os.path.dirname(d)  # fold_0/all -> fold_0
            rows.append(dict(path=rel, file=fn, orig_name=orig, subject=subject,
                             label=label, top_dir=top, parent_dir=d,
                             label_source=source if label is not None else "none"))
    df = pd.DataFrame(rows)
    if df.empty:
        print("  No images found. Check --cnmc_root.")
        return df

    print(f"\nTotal image files found      : {len(df):,}")
    lab = df[df.label.notna()]
    unl = df[df.label.isna()]
    print(f"Labelled images              : {len(lab):,}")
    print(f"Unlabelled images            : {len(unl):,}  (expected 2,586 = official final test set)")
    print(f"Expected labelled total      : 12,528 from 101 subjects (60 ALL, 41 HEM)")

    print("\nImages per top-level folder / label:")
    print(df.groupby(["top_dir", "label"], dropna=False).size().unstack(fill_value=0).to_string())

    subj = lab.groupby("subject").agg(n_images=("path", "size"),
                                      labels=("label", lambda s: sorted(set(int(x) for x in s))),
                                      folders=("parent_dir", lambda s: sorted(set(s))))
    subj["mixed_label"] = subj["labels"].apply(lambda l: len(l) > 1)
    subj["class"] = subj["labels"].apply(lambda l: "ALL" if l == [1] else ("HEM" if l == [0] else "MIXED"))
    print(f"\nLabelled subjects            : {len(subj)}")
    print(subj["class"].value_counts().to_string())
    print("\nImages per subject: min {} | median {} | max {}".format(
        subj.n_images.min(), int(subj.n_images.median()), subj.n_images.max()))
    if subj.mixed_label.any():
        print("\n!! Subjects with BOTH labels (check):")
        print(subj[subj.mixed_label].to_string())
    multi = subj[subj.folders.apply(len) > 1]
    if len(multi):
        print(f"\n!! {len(multi)} subjects appear in more than one folder (fold_0/1/2/validation):")
        print(multi[["n_images", "folders"]].head(20).to_string())
    else:
        print("\nOK: each subject sits in exactly one folder.")
    nosub = lab[lab.subject.isna()]
    if len(nosub):
        print(f"\n!! {len(nosub)} labelled images with no parsable subject ID, e.g. {nosub.file.iloc[0]}")

    if check_size:
        from PIL import Image
        sizes = Counter()
        for p in df.path.sample(min(300, len(df)), random_state=0):
            with Image.open(os.path.join(root, p)) as im:
                sizes[(im.size, im.mode)] += 1
        print("\nImage size/mode (sample of up to 300):", dict(sizes))

    if do_hash:
        print("\nHashing all images for exact duplicates (takes a few minutes)...")
        df["md5"] = [md5(os.path.join(root, p)) for p in df.path]
        dup = df[df.duplicated("md5", keep=False)].sort_values("md5")
        if len(dup):
            cross = dup.groupby("md5").subject.nunique()
            print(f"!! {len(dup)} files share a hash with another file; "
                  f"{int((cross > 1).sum())} hash groups span different subjects.")
            dup.to_csv(os.path.join(ARGS.out, "cnmc_exact_duplicates.csv"), index=False)
        else:
            print("OK: no exact duplicate images.")

    subj.to_csv(os.path.join(ARGS.out, "cnmc_subjects.csv"))
    df.to_csv(os.path.join(ARGS.out, "cnmc_manifest.csv"), index=False)
    print(f"\nSaved: cnmc_manifest.csv, cnmc_subjects.csv in {ARGS.out}")
    return df


def check_splits(manifest, splits_csv, split_col, path_col):
    hr("Split leakage check: " + splits_csv)
    sp = pd.read_csv(splits_csv)
    if split_col not in sp.columns or path_col not in sp.columns:
        sys.exit(f"Columns {split_col!r}/{path_col!r} not in {list(sp.columns)}")
    sp["file"] = sp[path_col].astype(str).apply(lambda p: os.path.basename(p.replace("\\", "/")))
    if "subject" not in sp.columns:
        if manifest is None or manifest.empty:
            sys.exit("Splits file has no 'subject' column; also pass --cnmc_root so it can be looked up.")
        sp = sp.merge(manifest[["file", "subject", "label"]].drop_duplicates("file"), on="file", how="left")
    miss = sp.subject.isna().sum()
    if miss:
        print(f"!! {miss} rows could not be matched to a subject")
    per = sp.groupby("subject")[split_col].nunique()
    leak = per[per > 1]
    print(f"Rows: {len(sp):,} | subjects: {sp.subject.nunique()} | values of '{split_col}': "
          f"{sorted(sp[split_col].unique().tolist())}")
    if len(leak):
        print(f"!! LEAKAGE: {len(leak)} subjects appear in more than one '{split_col}' value.")
        sp[sp.subject.isin(leak.index)].to_csv(os.path.join(ARGS.out, "split_leakage.csv"), index=False)
        print("   Details saved to split_leakage.csv. Use StratifiedGroupKFold(groups=subject).")
    else:
        print("OK: every subject is confined to one split value.")
    if "label" in sp.columns:
        t = sp.groupby([split_col, "label"]).agg(images=("file", "size"), subjects=("subject", "nunique"))
        print("\nPer split / label (images, subjects):")
        print(t.unstack(fill_value=0).to_string())


# ----------------------------------------------------------------------------- TARGET
SUBTYPE_KEYS = {
    "ETV6-RUNX1": ["etv6", "tel"],
    "BCR-ABL1": ["bcr", "abl"],
    "TCF3-PBX1": ["tcf3", "e2a", "pbx1"],
    "KMT2A-r": ["mll", "kmt2a"],
}


def read_any(path):
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    sep = "\t" if path.lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def patient_of(barcode):
    """TARGET-10-PAXXXX-09A-01R -> TARGET-10-PAXXXX"""
    parts = str(barcode).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 and parts[0].upper() == "TARGET" else str(barcode)


def audit_target(expr_path, clin_path, labels_path, label_col, id_col):
    hr("TARGET-ALL molecular data")
    if expr_path:
        ex = read_any(expr_path)
        print(f"Expression file shape: {ex.shape}")
        first = ex.columns[0]
        looks_samples_in_cols = sum(str(c).upper().startswith("TARGET") for c in ex.columns) > 5
        ids = [c for c in ex.columns if str(c).upper().startswith("TARGET")] if looks_samples_in_cols \
            else ex[first].astype(str).tolist()
        pts = Counter(patient_of(i) for i in ids)
        multi = {p: n for p, n in pts.items() if n > 1}
        print(f"Samples: {len(ids)} | unique patients: {len(pts)}")
        if multi:
            print(f"!! {len(multi)} patients have >1 sample (diagnosis/relapse/replicate). "
                  "Split by PATIENT, not sample, or keep one sample per patient.")
            print("   e.g.", list(multi.items())[:5])
        tissue = Counter(str(i).split("-")[3][:2] for i in ids if len(str(i).split("-")) > 3)
        if tissue:
            print("Sample-type codes (09=primary BM, 03=primary blood, 04/40=relapse, ...):", dict(tissue))
        num = ex.select_dtypes("number")
        if num.size:
            print(f"Value range: {num.min().min():.3g} .. {num.max().max():.3g}  "
                  "(raw TPM goes to thousands; log2(TPM+1) stays below ~20)")

    if clin_path:
        cl = read_any(clin_path)
        print(f"\nClinical file shape: {cl.shape}")
        for name, keys in SUBTYPE_KEYS.items():
            cols = [c for c in cl.columns if any(k in str(c).lower() for k in keys)]
            for c in cols[:3]:
                print(f"\n[{name}] column '{c}':")
                print(cl[c].astype(str).value_counts(dropna=False).head(8).to_string())

    if labels_path:
        lb = read_any(labels_path)
        if label_col not in lb.columns:
            sys.exit(f"--label_col {label_col!r} not in {list(lb.columns)}")
        print(f"\nYour processed labels ({labels_path}): {len(lb)} rows")
        vc = lb[label_col].value_counts()
        print(vc.to_string())
        k, n = len(vc), vc.sum()
        print("\nPer-class inverse-frequency weights w_c = N / (K * n_c):")
        for c, nc in vc.items():
            print(f"  {c:<25} n={nc:<5} w={n / (k * nc):.4f}")
        if k == 2:
            print("!! Only 2 classes found: the model was trained as binary, not 4-class.")
        if id_col in lb.columns:
            pts = lb[id_col].astype(str).apply(patient_of)
            print(f"Unique patients in label file: {pts.nunique()} (rows {len(lb)})")


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cnmc_root")
    ap.add_argument("--hash", action="store_true", help="md5 every image to find exact duplicates")
    ap.add_argument("--no_size", action="store_true", help="skip image size check")
    ap.add_argument("--splits_csv")
    ap.add_argument("--split_col", default="fold")
    ap.add_argument("--path_col", default="image_path")
    ap.add_argument("--target_expr")
    ap.add_argument("--target_clin")
    ap.add_argument("--target_labels")
    ap.add_argument("--label_col", default="subtype")
    ap.add_argument("--id_col", default="sample_id")
    ap.add_argument("--out", default="audit_report")
    ARGS = ap.parse_args()
    os.makedirs(ARGS.out, exist_ok=True)

    manifest = None
    if ARGS.cnmc_root:
        manifest = scan_cnmc(ARGS.cnmc_root, ARGS.hash, not ARGS.no_size)
    if ARGS.splits_csv:
        check_splits(manifest, ARGS.splits_csv, ARGS.split_col, ARGS.path_col)
    if ARGS.target_expr or ARGS.target_clin or ARGS.target_labels:
        audit_target(ARGS.target_expr, ARGS.target_clin, ARGS.target_labels, ARGS.label_col, ARGS.id_col)
    if not any([ARGS.cnmc_root, ARGS.splits_csv, ARGS.target_expr, ARGS.target_clin, ARGS.target_labels]):
        ap.print_help()
    print("\nDone. Send the printed report back for review.")
