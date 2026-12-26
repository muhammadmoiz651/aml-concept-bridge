"""
make_figures.py - final tables and figures for the concept-bridge paper.

Reads   runs/concept_bridge/<backbone>/{results.csv, nulls.npz, confusion_a*.csv, image_composition_by_class.csv,
        exploratory_leave_one_concept_out.csv}
        runs/reverse_img2gene/<backbone>/runs.csv   (supervised gene baseline with k labels per class, for context)
Writes  paper/table_main.csv          all analyses, both backbones, Holm-adjusted p for the secondary family
        paper/table_label_context.csv zero-label transfer vs supervised gene models with 1/2/4/8 labels per class
        paper/fig_composition.png     image-derived cell-type composition per AML-Hehr class
        paper/fig_nulls.png           observed balanced accuracy vs random-gene-set null
        paper/fig_confusion.png       image->gene confusion matrices (row-normalised)
        paper/fig_concept_ablation.png exploratory leave-one-concept-out

  python code\\make_figures.py
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#6b6a64", "#e1e0d9"
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SHORT = {"PRIMARY gene->image, HOVON profiles -> AML-Hehr 4 subtypes": "Gene→image, 4 AML subtypes (primary)",
         "secondary gene->image, 5 classes (control <- MILE Normal BM)": "Gene→image, 5 classes",
         "secondary image->gene, AML-Hehr profiles -> HOVON 4 subtypes": "Image→gene, HOVON",
         "external image->gene, AML-Hehr profiles -> MILE 3 fusions + Normal BM": "Image→gene, MILE (external)"}
BB = {"dinobloom_b": "DinoBloom-B", "dinov2_b": "DINOv2-B"}
CLASS_ORDER = ["control", "NPM1", "RUNX1_RUNX1T1", "CBFB_MYH11", "PML_RARA"]
CLASS_LABEL = {"control": "Control", "NPM1": "NPM1", "RUNX1_RUNX1T1": "RUNX1::RUNX1T1",
               "CBFB_MYH11": "CBFB::MYH11", "PML_RARA": "PML::RARA"}

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="paper")
ap.add_argument("--backbones", nargs="+", default=["dinobloom_b", "dinov2_b"])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ------------------------------------------------------------------ main table
res = []
for bb in a.backbones:
    d = pd.read_csv(os.path.join(a.runs, "concept_bridge", bb, "results.csv"))
    d["backbone"] = BB.get(bb, bb)
    d["idx"] = range(len(d))
    res.append(d)
res = pd.concat(res, ignore_index=True)
res["analysis_short"] = res.analysis.map(SHORT).fillna(res.analysis)
res["family"] = np.where(res.analysis.str.startswith("PRIMARY") & (res.backbone == "DinoBloom-B"), "primary", "secondary")
sec = res.family == "secondary"
res["p_holm"] = np.nan
res.loc[sec, "p_holm"] = holm(res.loc[sec, "p"])
res.loc[~sec, "p_holm"] = res.loc[~sec, "p"]
tab = res[["family", "analysis_short", "backbone", "bal_acc", "ci_lo", "ci_hi", "null_mean", "null_p95", "p", "p_holm"]]
tab.round(4).to_csv(os.path.join(a.out, "table_main.csv"), index=False)
print("Main table (Holm over the secondary family):\n" + tab.round(3).to_string(index=False))

# ------------------------------------------------------------------ label context
ctx = []
for bb in a.backbones:
    f = os.path.join(a.runs, "reverse_img2gene", bb, "runs.csv")
    if not os.path.exists(f):
        continue
    r = pd.read_csv(f)
    base = r[r.bank == "none"].groupby("budget").agg(bal_acc=("bal_acc", "mean"), sd=("bal_acc", "std"),
                                                     ext_mile=("ext_mile_bal_acc", "mean"))
    zl = res[(res.backbone == BB.get(bb, bb)) & res.analysis.str.contains("image->gene")]
    ctx.append(pd.DataFrame([dict(setting="zero gene labels (concept bridge)", backbone=BB.get(bb, bb),
                                  hovon_bal_acc=zl[zl.analysis.str.contains("HOVON")].bal_acc.iloc[0],
                                  mile_bal_acc=zl[zl.analysis.str.contains("MILE")].bal_acc.iloc[0])]))
if ctx:
    r = pd.read_csv(os.path.join(a.runs, "reverse_img2gene", a.backbones[0], "runs.csv"))
    base = r[r.bank == "none"].groupby("budget").agg(hovon_bal_acc=("bal_acc", "mean"),
                                                     mile_bal_acc=("ext_mile_bal_acc", "mean")).reset_index()
    base["setting"] = "supervised gene MLP, " + base.budget.astype(str) + " labels/class"
    base["backbone"] = "-"
    ctx = pd.concat(ctx + [base[["setting", "backbone", "hovon_bal_acc", "mile_bal_acc"]]], ignore_index=True)
    ctx.round(3).to_csv(os.path.join(a.out, "table_label_context.csv"), index=False)
    print("\nLabel context (MILE column for supervised rows = 3 fusion classes only):\n" + ctx.round(3).to_string(index=False))

# ------------------------------------------------------------------ fig: composition
comp = pd.read_csv(os.path.join(a.runs, "concept_bridge", a.backbones[0], "image_composition_by_class.csv"), index_col=0)
comp = comp.loc[[c for c in CLASS_ORDER if c in comp.index]] * 100
fig, ax = plt.subplots(figsize=(7.2, 2.6))
vmax = comp.values.max()
im = ax.imshow(comp.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
for i in range(comp.shape[0]):
    for j in range(comp.shape[1]):
        v = comp.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if v > 0.55 * vmax else INK)
ax.set_xticks(range(comp.shape[1]), [c.capitalize() for c in comp.columns], rotation=30, ha="right")
ax.set_yticks(range(comp.shape[0]), [CLASS_LABEL.get(c, c) for c in comp.index])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
cb.set_label("% of cells", color=MUTED)
cb.outline.set_visible(False)
ax.set_title(f"Image-derived cell-type composition per class ({BB.get(a.backbones[0])})", loc="left", fontsize=9,
             color=INK)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig_composition.png"))
plt.close(fig)

# ------------------------------------------------------------------ fig: nulls
n_an = res.idx.max() + 1
fig, axes = plt.subplots(len(a.backbones), n_an, figsize=(2.4 * n_an, 2.0 * len(a.backbones)), squeeze=False,
                         sharey="row")
for r_, bb in enumerate(a.backbones):
    nz = np.load(os.path.join(a.runs, "concept_bridge", bb, "nulls.npz"))
    d = res[res.backbone == BB.get(bb, bb)].set_index("idx")
    for c_ in range(n_an):
        ax = axes[r_, c_]
        null = nz[f"a{c_}"]
        ax.hist(null, bins=30, color="#c3c2b7", edgecolor="#ffffff", linewidth=0.5)
        obs, padj = d.loc[c_, "bal_acc"], d.loc[c_, "p_holm"]
        ax.axvline(obs, color=BLUE, lw=2)
        ax.text(obs, ax.get_ylim()[1] * 0.92, f" {obs:.2f}\n p={padj:.3f}", color=INK, fontsize=7, va="top",
                ha="left" if obs < 0.6 * max(0.75, obs + 0.1) else "right")
        hi = max(0.75, obs + 0.1)
        ax.set_xlim(0.0, hi)
        ax.grid(axis="y", color=GRID, lw=0.5)
        if r_ == 0:
            ax.set_title(SHORT.get(d.loc[c_, "analysis"], d.loc[c_, "analysis"]), fontsize=7.5, color=INK)
        if c_ == 0:
            ax.set_ylabel(f"{BB.get(bb, bb)}\nnull count", color=MUTED)
        if r_ == len(a.backbones) - 1:
            ax.set_xlabel("balanced accuracy", color=MUTED)
fig.suptitle("Observed (blue) vs 1,000 random gene sets (grey); p Holm-adjusted for secondary analyses",
             x=0.01, ha="left", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig_nulls.png"))
plt.close(fig)

# ------------------------------------------------------------------ fig: confusion (image -> gene)
bb = a.backbones[0]
pick = [i for i in range(n_an) if "image->gene" in res[(res.backbone == BB.get(bb, bb)) & (res.idx == i)].analysis.iloc[0]]
fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.2), squeeze=False)
for ax, i in zip(axes[0], pick):
    cm = pd.read_csv(os.path.join(a.runs, "concept_bridge", bb, f"confusion_a{i}.csv"), index_col=0)
    M = cm.values / cm.values.sum(1, keepdims=True)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for r_ in range(M.shape[0]):
        for c_ in range(M.shape[1]):
            ax.text(c_, r_, f"{M[r_, c_]:.2f}\n({cm.values[r_, c_]})", ha="center", va="center", fontsize=7,
                    color="#ffffff" if M[r_, c_] > 0.55 else INK)
    lab = [c.replace("-", "::") if c != "Normal BM" else c for c in cm.columns]
    ax.set_xticks(range(len(lab)), lab, rotation=30, ha="right")
    ax.set_yticks(range(len(lab)), lab)
    ax.set_xlabel("predicted (image-derived profiles)", color=MUTED)
    ax.set_ylabel("true gene-expression subtype", color=MUTED)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    t = res[(res.backbone == BB.get(bb, bb)) & (res.idx == i)].iloc[0]
    ax.set_title(f"{SHORT.get(t.analysis, t.analysis)}\nbalanced acc {t.bal_acc:.2f} [{t.ci_lo:.2f}, {t.ci_hi:.2f}]",
                 fontsize=8, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(a.out, "fig_confusion.png"))
plt.close(fig)

# ------------------------------------------------------------------ fig: exploratory ablation
f = os.path.join(a.runs, "concept_bridge", bb, "exploratory_leave_one_concept_out.csv")
if os.path.exists(f):
    loo = pd.read_csv(f).pivot(index="concept", columns="cohort", values="drop")
    loo = loo.loc[loo.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(loo))
    h = 0.38
    for k, (coh, col) in enumerate(zip(loo.columns, [BLUE, ORANGE])):
        ax.barh(y + (k - 0.5) * h, loo[coh], height=h - 0.04, color=col, label=coh)
    ax.axvline(0, color="#c3c2b7", lw=1)
    ax.set_yticks(y, [c.capitalize() for c in loo.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("drop in balanced accuracy when the concept is removed", color=MUTED)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Exploratory leave-one-concept-out ({BB.get(bb, bb)})", loc="left", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_concept_ablation.png"))
    plt.close(fig)

print(f"\nSaved tables and figures to {a.out}/")
