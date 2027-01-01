"""
make_splits.py - subject-level splits for C-NMC (Step 2).

Input : cnmc_manifest.csv produced by audit_dataset.py
Output: splits/cnmc_splits.csv  (one row per repeat x fold x subject, role = train/val/test)
        splits/cnmc_split_summary.csv

Two schemes are written into the same file:
  repeat 0..R-1 : repeated stratified 5-fold CV over ALL labelled subjects (main results)
  repeat = -1   : official scheme - train/val from the 73 training subjects,
                  test = the 28 preliminary-phase subjects (second, fixed hold-out)

A subject never appears in two roles inside the same (repeat, fold).
Run once and never regenerate: every experiment reads this file.

Duplicate handling (--dups audit_report/cnmc_exact_duplicates.csv):
  * identical images (same md5) are kept once
  * subjects that share any identical image are merged into one "group"
    (e.g. UID_20 + UID_21) and a group is never split across train/test

  python make_splits.py --manifest audit_report/cnmc_manifest.csv --dups audit_report/cnmc_exact_duplicates.csv --out splits
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--dups", help="cnmc_exact_duplicates.csv from audit_dataset.py --hash")
ap.add_argument("--links", help="links.csv from near_duplicates.py: subject pairs sharing near-identical cells are merged into one group")
ap.add_argument("--out", default="splits")
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--val_frac", type=float, default=0.15, help="share of training subjects kept for early stopping")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

m = pd.read_csv(args.manifest)
m = m[m.label.notna() & m.subject.notna()].copy()
m["label"] = m.label.astype(int)

# ---- duplicates: drop repeated copies, merge subjects that share images into groups
parent = {x: x for x in m.subject.unique()}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


if args.dups:
    d = pd.read_csv(args.dups)
    d = d[d.label.notna() & d.subject.notna()]
    drop = []
    for _, g in d.groupby("md5"):
        subs = sorted(set(g.subject))
        for a in subs[1:]:
            parent[find(a)] = find(subs[0])
        drop += g.path.iloc[1:].tolist()  # keep the first copy
    before = len(m)
    m = m[~m.path.isin(drop)].copy()
    print(f"Removed {before - len(m)} duplicate image copies -> {len(m)} images")
if args.links:
    lk = pd.read_csv(args.links)
    pairs = sorted({tuple(sorted(p)) for p in zip(lk.subject_i, lk.subject_j)})
    for a_, b_ in pairs:
        if a_ in parent and b_ in parent:
            parent[find(b_)] = find(a_)
    print(f"Near-duplicate links merged: {pairs}")
m["group"] = m.subject.map(find)
merged = m.groupby("group").subject.unique()
merged = merged[merged.apply(len) > 1]
for gname, members in merged.items():
    print(f"  merged group {gname}: {sorted(members)}")
os.makedirs(args.out, exist_ok=True)
m.to_csv(os.path.join(args.out, "cnmc_manifest_clean.csv"), index=False)

# one row per subject; a subject must have a single label
subj = m.groupby("group").agg(n_subjects=("subject", "nunique"), label=("label", "max"), n_labels=("label", "nunique"),
                                n_images=("path", "size"),
                                where=("path", lambda s: "prelim" if s.str.lower().str.contains("prelim|validation").any()
                                       else "train"))
bad = subj[subj.n_labels > 1]
if len(bad):
    raise SystemExit(f"Groups with two labels, fix first: {list(bad.index)}")
print(f"Subjects: {m.subject.nunique()} -> split units (groups): {len(subj)}  (ALL {int((subj.label == 1).sum())}, HEM {int((subj.label == 0).sum())}); "
      f"images: {int(subj.n_images.sum())}")
print("Official phase of subjects:", subj["where"].value_counts().to_dict())

rows = []


def add(rep, fold, train_s, test_s, seed):
    tr, va = train_test_split(train_s, test_size=args.val_frac, random_state=seed,
                              stratify=subj.loc[train_s, "label"])
    for role, ss in (("train", tr), ("val", va), ("test", test_s)):
        for s in ss:
            rows.append(dict(repeat=rep, fold=fold, group=s, role=role, label=int(subj.at[s, "label"]),
                             n_images=int(subj.at[s, "n_images"])))


ids = subj.index.to_numpy()
y = subj.label.to_numpy()
for r in range(args.repeats):
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=1000 + r)
    for f, (tr_i, te_i) in enumerate(skf.split(ids, y)):
        add(r, f, ids[tr_i], ids[te_i], seed=2000 + 10 * r + f)

off_train = subj.index[subj["where"] == "train"].to_numpy()
off_test = subj.index[subj["where"] == "prelim"].to_numpy()
if len(off_test):
    add(-1, 0, off_train, off_test, seed=7)

sp = pd.DataFrame(rows)

# hard checks
for (r, f), g in sp.groupby(["repeat", "fold"]):
    assert g.group.is_unique, f"group in two roles at repeat {r} fold {f}"
for r, g in sp[(sp.repeat >= 0) & (sp.role == "test")].groupby("repeat"):
    assert g.group.nunique() == len(subj), f"repeat {r}: not every group tested exactly once"

summ = (sp.groupby(["repeat", "fold", "role", "label"])
          .agg(groups=("group", "size"), images=("n_images", "sum"))
          .unstack("label", fill_value=0))
summ.columns = [f"{a}_{'ALL' if b == 1 else 'HEM'}" for a, b in summ.columns]
sp.to_csv(os.path.join(args.out, "cnmc_splits.csv"), index=False)
summ.to_csv(os.path.join(args.out, "cnmc_split_summary.csv"))
print(summ.loc[[0]].to_string())
if len(off_test):
    print(summ.loc[[-1]].to_string())
# expand to subject level so every later script can join on subject
sp = sp.merge(m[["subject", "group"]].drop_duplicates(), on="group")
# official hold-out: test = official prelim subjects only; a training subject linked to a prelim subject
# is removed from that split (neither trained on nor added to the official test set)
sub_where = m.groupby("subject").path.apply(lambda s: "prelim" if s.str.lower().str.contains("prelim|validation").any() else "train")
mixed = subj.index[[sub_where[m.subject[m.group == g].unique()].nunique() > 1 for g in subj.index]]
if len(mixed):
    out = (sp.repeat == -1) & sp.group.isin(mixed) & (sp.subject.map(sub_where) == "train")
    print(f"Official hold-out: removed linked training subjects {sorted(sp.subject[out].unique())} (groups {list(mixed)})")
    sp = sp[~out]
sp.to_csv(os.path.join(args.out, "cnmc_splits.csv"), index=False)
print(f"\nSaved {len(sp)} rows to {args.out}/cnmc_splits.csv (+ cnmc_manifest_clean.csv) - do not regenerate.")
