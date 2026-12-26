"""
train_mil.py - Step 5/6: patient-level multiple instance learning on frozen cell features.

Bag = all cells of one patient group (subjects merged when they share identical images).
Training uses random sub-bags (--subbag cells per bag per step) so ~70 training patients
give many different bags; validation/test use each patient's FULL bag.

Pooling variants (--pool), for the ablation table:
  mean        mean of projected cell features
  max         max over projected cell features
  attn        ABMIL attention, non-gated (tanh)
  gated       ABMIL gated attention (tanh * sigmoid)   <- default
  gated_inst  gated + CLAM-style instance loss on top/bottom-k attended cells (--inst_w)

Outputs in runs/step5_mil/<backbone>_<pool>[_tag]/ :
  runs.csv          one row per repeat x fold (val-selected epoch, test metrics)
  patient_preds.csv every test patient's probability, per repeat x fold
  attention/        per-cell attention for test patients (for heatmaps / error analysis)
  summary.txt       mean +- SD over folds and over repeats (pooled per repeat)

  python code\\train_mil.py --backbone dinobloom_b --pool gated --smoke
  python code\\train_mil.py --backbone dinobloom_b --pool gated
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score, matthews_corrcoef, roc_auc_score,
                             roc_curve)

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", required=True)
ap.add_argument("--pool", default="gated", choices=["mean", "max", "attn", "gated", "gated_inst"])
ap.add_argument("--features", default="features")
ap.add_argument("--splits", default="splits/cnmc_splits.csv")
ap.add_argument("--out", default="runs/step5_mil")
ap.add_argument("--tag", default="")
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--dropout", type=float, default=0.25)
ap.add_argument("--subbag", type=int, default=64, help="cells sampled per training bag")
ap.add_argument("--bags_per_step", type=int, default=16)
ap.add_argument("--steps_per_epoch", type=int, default=50)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--inst_w", type=float, default=0.3, help="instance-loss weight (gated_inst)")
ap.add_argument("--inst_k", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--only_repeat", type=int, default=None, help="run a single repeat (e.g. -1 = official hold-out)")
ap.add_argument("--smoke", action="store_true", help="1 fold, 3 epochs")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
name = f"{a.backbone}_{a.pool}" + (f"_{a.tag}" if a.tag else "") + ("_smoke" if a.smoke else "")
od = os.path.join(a.out, name)
os.makedirs(os.path.join(od, "attention"), exist_ok=True)
json.dump(vars(a), open(os.path.join(od, "config.json"), "w"), indent=2)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ data
X = np.load(os.path.join(a.features, a.backbone, "feats.npy")).astype(np.float32)
idx = pd.read_csv(os.path.join(a.features, a.backbone, "index.csv"))
sp = pd.read_csv(a.splits)
group_of = dict(zip(sp.subject, sp.group))
idx["group"] = idx.subject.map(group_of)
assert idx.group.notna().all(), "cells without a split entry"
bag_cells = {g: np.where(idx.group.to_numpy() == g)[0] for g in idx.group.unique()}
bag_label = idx.groupby("group").label.first().astype(int).to_dict()
gsplit = sp.drop_duplicates(["repeat", "fold", "group"])
keys = sorted(gsplit.groupby(["repeat", "fold"]).groups, key=lambda k: (k[0] < 0, k))
if a.only_repeat is not None:
    keys = [k for k in keys if k[0] == a.only_repeat]
if a.smoke:
    keys, a.epochs = keys[:1], 3
print(f"{a.backbone}: {X.shape}, {len(bag_cells)} patient bags, {len(keys)} splits, device {dev}")


# ------------------------------------------------------------------ model
class MIL(nn.Module):
    def __init__(self, d, h, pool, p):
        super().__init__()
        self.pool = pool
        self.proj = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p))
        if pool in ("attn", "gated", "gated_inst"):
            self.att_v = nn.Linear(h, h // 2)
            self.att_u = nn.Linear(h, h // 2) if pool != "attn" else None
            self.att_w = nn.Linear(h // 2, 1)
        self.head = nn.Linear(h, 1)
        self.inst = nn.Linear(h, 2) if pool == "gated_inst" else None

    def forward(self, x):  # x: (n, d) one bag
        hcell = self.proj(x)
        att = None
        if self.pool == "mean":
            z = hcell.mean(0)
        elif self.pool == "max":
            z = hcell.max(0).values
        else:
            v = torch.tanh(self.att_v(hcell))
            if self.att_u is not None:
                v = v * torch.sigmoid(self.att_u(hcell))
            att = torch.softmax(self.att_w(v).squeeze(-1), 0)
            z = (att.unsqueeze(-1) * hcell).sum(0)
        return self.head(z).squeeze(-1), att, hcell


def instance_loss(model, att, hcell, k):
    """CLAM-style: top-k attended cells -> pseudo-positive, bottom-k -> pseudo-negative."""
    k = min(k, len(att) // 2)
    if k < 1:
        return hcell.new_zeros(())
    top, bot = att.topk(k).indices, (-att).topk(k).indices
    logits = model.inst(torch.cat([hcell[top], hcell[bot]]))
    tgt = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(logits.device)
    return F.cross_entropy(logits, tgt)


def bag_probs(model, Xt, groups):
    model.eval()
    out, atts = [], {}
    with torch.no_grad():
        for g in groups:
            logit, att, _ = model(Xt[bag_cells[g]])
            out.append(torch.sigmoid(logit).item())
            if att is not None:
                atts[g] = att.cpu().numpy()
    return np.array(out), atts


def scores(y, p, thr):
    return dict(auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                bacc=balanced_accuracy_score(y, (p >= 0.5).astype(int)),
                bacc_valthr=balanced_accuracy_score(y, (p >= thr).astype(int)),
                mcc=matthews_corrcoef(y, (p >= thr).astype(int)))


# ------------------------------------------------------------------ CV loop
rows, preds = [], []
t_all = time.time()
for (r, f) in keys:
    seed_all(a.seed + 100 * max(r, 0) + f)
    s = gsplit[(gsplit.repeat == r) & (gsplit.fold == f)]
    tr, va, te = (s[s.role == k].group.tolist() for k in ("train", "val", "test"))
    tr_cells = np.concatenate([bag_cells[g] for g in tr])
    mu, sd = X[tr_cells].mean(0), X[tr_cells].std(0) + 1e-6  # train-only standardisation
    Xt = torch.from_numpy((X - mu) / sd).to(dev)

    ytr = np.array([bag_label[g] for g in tr])
    pos, neg = [g for g in tr if bag_label[g] == 1], [g for g in tr if bag_label[g] == 0]
    model = MIL(X.shape[1], a.hidden, a.pool, a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    yva = np.array([bag_label[g] for g in va])
    best, best_state, bad = np.inf, None, 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        for _ in range(a.steps_per_epoch):
            # class-balanced batch of bags, random sub-bag of cells from each
            batch = [random.choice(pos) if i % 2 else random.choice(neg) for i in range(a.bags_per_step)]
            loss = 0.0
            for g in batch:
                c = bag_cells[g]
                c = np.random.choice(c, min(a.subbag, len(c)), replace=False)
                logit, att, hcell = model(Xt[c])
                l = F.binary_cross_entropy_with_logits(logit, torch.tensor(float(bag_label[g]), device=dev))
                if a.pool == "gated_inst" and bag_label[g] == 1:
                    l = l + a.inst_w * instance_loss(model, att, hcell, a.inst_k)
                loss = loss + l / len(batch)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        pva, _ = bag_probs(model, Xt, va)
        vloss = F.binary_cross_entropy(torch.tensor(pva).clamp(1e-6, 1 - 1e-6), torch.tensor(yva, dtype=torch.float64)).item()
        if vloss < best - 1e-4:
            best, bad, best_ep = vloss, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)

    # threshold from validation patients (Youden), applied unchanged to test
    pva, _ = bag_probs(model, Xt, va)
    if len(set(yva)) > 1:
        fpr, tpr, th = roc_curve(yva, pva)
        thr = float(np.clip(th[np.argmax(tpr - fpr)], 0.01, 0.99))
    else:
        thr = 0.5
    pte, atts = bag_probs(model, Xt, te)
    yte = np.array([bag_label[g] for g in te])
    row = dict(repeat=r, fold=f, best_epoch=best_ep, val_loss=best, thr=thr, n_test=len(te),
               seconds=round(time.time() - t0), **scores(yte, pte, thr))
    rows.append(row)
    for g, p in zip(te, pte):
        preds.append(dict(repeat=r, fold=f, group=g, label=bag_label[g], prob=p, thr=thr))
    if atts:
        att_rows = []
        for g, weights in atts.items():
            for c, wgt in zip(bag_cells[g], weights):
                att_rows.append(dict(group=g, path=idx.path.iat[c], attention=float(wgt)))
        pd.DataFrame(att_rows).to_csv(os.path.join(od, "attention", f"r{r}_f{f}.csv"), index=False)
    print(f"  repeat {r:>2} fold {f}  ep {best_ep:>2}  test AUC {row['auc']:.3f}  bacc {row['bacc']:.3f}  "
          f"bacc@val-thr {row['bacc_valthr']:.3f}  ({row['seconds']}s)", flush=True)

runs = pd.DataFrame(rows); pr = pd.DataFrame(preds)
runs.to_csv(os.path.join(od, "runs.csv"), index=False)
pr.to_csv(os.path.join(od, "patient_preds.csv"), index=False)

lines = [f"{name}  ({time.time() - t_all:.0f}s)"]
cv, ho = runs[runs.repeat >= 0], runs[runs.repeat < 0]
if len(cv):
    lines.append("Per fold, mean +- SD: " + "  ".join(
        f"{m} {cv[m].mean():.3f}+-{cv[m].std():.3f}" for m in ("auc", "bacc", "bacc_valthr", "mcc")))
    pooled = []
    for r, g in pr[pr.repeat >= 0].groupby("repeat"):  # every patient tested once per repeat
        pooled.append(dict(auc=roc_auc_score(g.label, g.prob),
                           bacc=balanced_accuracy_score(g.label, (g.prob >= g.thr).astype(int))))
    pooled = pd.DataFrame(pooled)
    lines.append(f"Pooled per repeat ({len(pooled)} repeats x {pr[pr.repeat >= 0].group.nunique()} patients): "
                 f"AUC {pooled.auc.mean():.3f}+-{pooled.auc.std():.3f}  bacc@val-thr {pooled.bacc.mean():.3f}+-{pooled.bacc.std():.3f}")
if len(ho):
    h = ho.iloc[0]
    lines.append(f"Official hold-out: AUC {h.auc:.3f}  bacc {h.bacc:.3f}  bacc@val-thr {h.bacc_valthr:.3f}  MCC {h.mcc:.3f}")
open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines) + f"\nSaved to {od}")
