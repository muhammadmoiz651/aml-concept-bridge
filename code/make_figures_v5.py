"""Figures of manuscript v5 (Fig. 2, Fig. 3a, Fig. 3b, Supplementary Figs. S1 and S2).

Usage: python make_figures_v5.py <audit_dir> <beataml_audit_dir> <out_dir>
audit_dir: output of tierA_audit.py (runs_v4/audit); beataml_audit_dir: output of beataml_audit.py.
Fig. 3a uses the planned random-gene-set null summaries reported in Tables 6 and 7.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, B, O = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.titlelocation": "left"})
CN = ["blast", "promyelocyte", "myelocyte", "neutrophil", "monocyte", "eosinophil", "basophil", "lymphocyte", "erythroblast"]
CL = {"control": "Control", "CBFB_MYH11": "CBFB::MYH11", "NPM1": "NPM1", "PML_RARA": "PML::RARA", "RUNX1_RUNX1T1": "RUNX1::RUNX1T1"}


def save(fig, name):
    fig.savefig(os.path.join(O, name + ".png")); fig.savefig(os.path.join(O, name + ".pdf")); plt.close(fig)


def composition(enc, name):
    c = pd.read_csv(os.path.join(A, f"composition_soft_{enc}.csv"))
    order = ["control", "NPM1", "RUNX1_RUNX1T1", "CBFB_MYH11", "PML_RARA"]
    M = np.array([c[c.label == k][CN].mean().values * 100 for k in order]); n = [(c.label == k).sum() for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), layout="constrained")
    im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.55 * M.max() else "black")
    ax.set_xticks(range(9), [x.capitalize() for x in CN], rotation=30, ha="right")
    ax.set_yticks(range(5), [f"{CL[k]} (n = {m})" for k, m in zip(order, n)])
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.9).set_label("Mean predicted posterior (%)")
    save(fig, name)


composition("dinobloom_b", "fig2_composition_dinobloom")
composition("dinov2_b", "figS2_composition_dinov2")

rows = [("Image→gene, HOVON (4)", .25, [(.506, .426, .581, .249, .372), (.497, .426, .569, .248, .363)]),
        ("Image→gene, MILE (3 fus. + normal)", .25, [(.596, .527, .663, .250, .368), (.401, .334, .468, .249, .368)]),
        ("Image→gene, BeatAML (4)", .25, [(.530, .425, .625, .253, .409), (.531, .431, .627, .253, .408)]),
        ("Gene→image, HOVON profiles (4), primary", .25, [(.317, .233, .403, .249, .410), (.303, .224, .387, .248, .377)]),
        ("Gene→image, HOVON + normal (5)", .20, [(.389, .321, .455, .196, .370), (.343, .277, .410, .196, .365)]),
        ("Gene→image, BeatAML profiles (4)", .25, [(.473, .391, .553, .249, .411), (.414, .333, .496, .248, .373)])]
fig, ax = plt.subplots(figsize=(7.08, 3.4), layout="constrained")
cols, mk, names = ["#1f5fa8", "#e08a1e"], ["o", "s"], ["DinoBloom-B", "DINOv2-B"]
for i, (lab, ch, vals) in enumerate(rows):
    y = len(rows) - 1 - i
    for e, (o, lo, hi, nm, n95) in enumerate(vals):
        yy = y + (0.17 if e == 0 else -0.17)
        ax.add_patch(plt.Rectangle((nm, yy - 0.07), n95 - nm, 0.14, color="#cfcfcf", lw=0, zorder=1))
        ax.plot([lo, hi], [yy, yy], color=cols[e], lw=1.2, zorder=2)
        ax.plot(o, yy, mk[e], color=cols[e], ms=5, zorder=3, label=names[e] if i == 0 else None)
    ax.plot([ch, ch], [y - 0.42, y + 0.42], ls="--", color="#6B6B6B", lw=0.8, zorder=0)
ax.add_patch(plt.Rectangle((0, 0), 0, 0, color="#cfcfcf", label="Random-gene null, mean to 95th pct."))
ax.plot([], [], ls="--", color="#6B6B6B", lw=0.8, label="Chance")
ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1]); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlim(0.15, 0.72); ax.set_xlabel("Balanced accuracy (dot: observed, line: 95% bootstrap CI)")
ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
fig.legend(loc="outside lower center", ncols=4, frameon=False)
save(fig, "fig3a_nulls")

lab = lambda s: s.replace("-", "::").replace("Normal BM", "Normal marrow")
mats = [("HOVON (n = 230)", pd.read_csv(os.path.join(A, "confusion_dinobloom_b_HOVON4.csv"), index_col=0)),
        ("MILE (n = 179)", pd.read_csv(os.path.join(A, "confusion_dinobloom_b_MILE4.csv"), index_col=0)),
        ("BeatAML (n = 189)", pd.read_csv(os.path.join(B, "confusion_dinobloom_b_BeatAML4.csv"), index_col=0))]
fig, axs = plt.subplots(1, 3, figsize=(7.08, 3.0), layout="constrained")
for ax, (t, m) in zip(axs, mats):
    C = m.values; R = C / C.sum(1, keepdims=True); K = C.shape[0]
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=7, color="white" if R[i, j] > 0.55 else "black")
    for j in range(K):
        ax.text(j, K - 0.25, str(C[:, j].sum()), ha="center", va="center", fontsize=7, fontweight="bold")
    ax.text(-0.6, K - 0.25, "Total", ha="right", va="center", fontsize=7, fontweight="bold")
    ax.set_ylim(K + 0.15, -0.5)
    ax.set_xticks(range(K), [lab(x) for x in m.columns], rotation=40, ha="right")
    ax.set_yticks(range(K), [f"{lab(x)} ({C[i].sum()})" for i, x in enumerate(m.index)])
    ax.set_title(t); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
fig.supxlabel("Predicted class (bold: number of predictions)", fontsize=9); fig.supylabel("True class (n)", fontsize=9)
save(fig, "fig3b_confusion")

d = pd.read_csv(os.path.join(A, "concept_leave_out_ci_dinobloom_b.csv"))
b = pd.read_csv(os.path.join(B, "concept_leave_out_ci_BeatAML.csv")); b = b[b.encoder == "dinobloom_b"].assign(task="BeatAML4")
d = pd.concat([d, b])
fig, axs = plt.subplots(1, 3, figsize=(7.08, 3.0), sharey=True, layout="constrained")
for ax, (t, ttl) in zip(axs, [("HOVON4", "HOVON (4 classes)"), ("MILE4", "MILE (3 fusions + normal)"), ("BeatAML4", "BeatAML (4 classes)")]):
    s = d[d.task == t].set_index("concept").loc[CN]; y = np.arange(9)[::-1]
    ax.axvline(0, color="#6B6B6B", lw=0.8)
    for yy, lo, hi, v in zip(y, s.ci_lo, s.ci_hi, s.delta_ba):
        c = "#1f5fa8" if v > 0 else "#b04a1e"
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.2); ax.plot(v, yy, "o" if v > 0 else "D", color=c, ms=4.5)
    ax.set_title(ttl); ax.set_xlim(-0.14, 0.25); ax.grid(axis="x", color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
axs[0].set_yticks(np.arange(9)[::-1], [c.capitalize() for c in CN])
fig.supxlabel("Δ balanced accuracy = full − without concept (95% paired bootstrap CI); negative: removal helps", fontsize=8)
save(fig, "figS1_concept_leave_out")
print("figures written to", O)
