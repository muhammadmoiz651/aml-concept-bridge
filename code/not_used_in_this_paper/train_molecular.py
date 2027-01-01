"""
train_molecular.py - Step 7d: molecular subtype classifier, within-cohort CV and cross-cohort
external validation (TARGET RNA-seq <-> MILE microarray).

Inputs
  data/target_meta/expr_log2tpm_proteincoding.csv.gz, genes.csv, labels.csv
  data/mile/mile_expr_symbols.csv.gz, mile_labels.csv
Class sets (--classes)
  ball6 : ETV6-RUNX1, TCF3-PBX1, BCR-ABL1, KMT2A-r, High hyperdiploid, Other B-ALL
  all7  : ball6 + T-ALL
Cross-platform handling
  genes = symbols present in both cohorts; each sample is rank-transformed across those genes
  (--norm rank, platform-robust) or z-scored per sample (--norm zscore); the top-N genes are
  chosen by variance in the TRAINING data only.
Models (--models)
  logreg  multinomial L2 logistic regression, class-balanced
  mlp     sklearn MLP (256-128)
  gae     GeneAttentionEncoder from the original paper (2000->1024->512, gated self-attention,
          ->256 embedding ->128 ->K), per-class inverse-frequency weights, early stopping
Protocols
  cv_mile, cv_target : repeated stratified 5-fold CV (5 repeats) inside one cohort
  mile2target, target2mile : train on one cohort, test on the other (external validation)

Outputs runs/step7_molecular/<classes>_<norm>_<ngenes>/: metrics.csv, per_class.csv,
confusion_<protocol>_<model>.csv, predictions.csv, summary.txt

  python code\\train_molecular.py --classes ball6 --models logreg mlp gae
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

BALL6 = ["ETV6-RUNX1", "TCF3-PBX1", "BCR-ABL1", "KMT2A-r", "High hyperdiploid", "Other B-ALL"]

ap = argparse.ArgumentParser()
ap.add_argument("--target_dir", default="data/target_meta")
ap.add_argument("--mile_dir", default="data/mile")
ap.add_argument("--classes", default="ball6", choices=["ball6", "all7"])
ap.add_argument("--norm", default="rank", choices=["rank", "zscore"])
ap.add_argument("--ngenes", type=int, default=2000)
ap.add_argument("--models", nargs="+", default=["logreg", "mlp", "gae"])
ap.add_argument("--protocols", nargs="+", default=["cv_mile", "cv_target", "mile2target", "target2mile"])
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for external-test CIs")
ap.add_argument("--out", default="runs/step7_molecular")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--smoke", action="store_true", help="1 repeat, 2 folds, 50 bootstrap, few epochs")
a = ap.parse_args()
if a.smoke:
    a.repeats, a.boot = 1, 50
CLASSES = BALL6 + (["T-ALL"] if a.classes == "all7" else [])
K = len(CLASSES)
od = os.path.join(a.out, f"{a.classes}_{a.norm}_{a.ngenes}" + ("_smoke" if a.smoke else ""))
os.makedirs(od, exist_ok=True)

# ------------------------------------------------------------------ data
t_expr = pd.read_csv(os.path.join(a.target_dir, "expr_log2tpm_proteincoding.csv.gz"), index_col=0)
t_genes = pd.read_csv(os.path.join(a.target_dir, "genes.csv"))
t_expr.columns = t_expr.columns.map(dict(zip(t_genes.gene_id, t_genes.gene_name)))
t_expr = t_expr.T.groupby(level=0).max().T  # duplicate symbols -> max
t_lab = pd.read_csv(os.path.join(a.target_dir, "labels.csv")).set_index("patient").subtype
m_expr = pd.read_csv(os.path.join(a.mile_dir, "mile_expr_symbols.csv.gz"), index_col=0)
m_lab = pd.read_csv(os.path.join(a.mile_dir, "mile_labels.csv")).set_index("sample").subtype

common = sorted(set(t_expr.columns) & set(m_expr.columns))
t_ids = [p for p in t_expr.index if t_lab.get(p) in CLASSES]
m_ids = [s for s in m_expr.index if m_lab.get(s) in CLASSES]
T = t_expr.loc[t_ids, common].to_numpy(np.float32)
M = m_expr.loc[m_ids, common].to_numpy(np.float32)
yT = np.array([CLASSES.index(t_lab[p]) for p in t_ids])
yM = np.array([CLASSES.index(m_lab[s]) for s in m_ids])


def per_sample_norm(X):
    if a.norm == "rank":
        r = X.argsort(1).argsort(1).astype(np.float32)
        return r / (X.shape[1] - 1) - 0.5
    mu, sd = X.mean(1, keepdims=True), X.std(1, keepdims=True) + 1e-6
    return (X - mu) / sd


T, M = per_sample_norm(T), per_sample_norm(M)
counts = pd.DataFrame({"TARGET": pd.Series(yT).value_counts(), "MILE": pd.Series(yM).value_counts()}).fillna(0).astype(int)
counts.index = [CLASSES[i] for i in counts.index]
print(f"Shared genes: {len(common)} | TARGET {len(yT)} | MILE {len(yM)} | classes {K}\n{counts.to_string()}")


# ------------------------------------------------------------------ models
def class_weights(y):
    n = np.bincount(y, minlength=K).astype(float)
    return np.where(n > 0, len(y) / (K * np.maximum(n, 1)), 0.0)


def fit_predict(model, Xtr, ytr, Xte, seed):
    if model == "logreg":
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000).fit(sc.transform(Xtr), ytr)
        P = np.zeros((len(Xte), K)); P[:, m.classes_] = m.predict_proba(sc.transform(Xte))
        return P
    if model == "mlp":
        sc = StandardScaler().fit(Xtr)
        # oversample rare classes so the MLP sees them (MLPClassifier has no class weights)
        rng = np.random.RandomState(seed)
        n_max = np.bincount(ytr).max()
        idx = np.concatenate([rng.choice(np.where(ytr == c)[0], n_max, replace=True)
                              for c in np.unique(ytr)])
        m = MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=300, early_stopping=True,
                          random_state=seed).fit(sc.transform(Xtr)[idx], ytr[idx])
        P = np.zeros((len(Xte), K)); P[:, m.classes_] = m.predict_proba(sc.transform(Xte))
        return P
    if model == "gae":
        return fit_gae(Xtr, ytr, Xte, seed)
    raise ValueError(model)


def fit_gae(Xtr, ytr, Xte, seed):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    strat = ytr if np.bincount(ytr).min() >= 2 else None
    tr_i, va_i = train_test_split(np.arange(len(ytr)), test_size=0.15, random_state=seed, stratify=strat)

    class GAE(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.enc = nn.Sequential(nn.Linear(d, 1024), nn.BatchNorm1d(1024), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3))
            s.v, s.u, s.o = nn.Linear(512, 256), nn.Linear(512, 256), nn.Linear(256, 512)
            s.emb = nn.Sequential(nn.Linear(512, 256), nn.GELU())
            s.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, K))

        def forward(s, x):
            h = s.enc(x)
            h = h + s.o(torch.tanh(s.v(h)) * torch.sigmoid(s.u(h)))  # gated self-attention (residual)
            return s.head(s.emb(h))

    net = GAE(Xtr.shape[1]).to(dev)
    w = torch.tensor(class_weights(ytr[tr_i]), dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    Xt = torch.from_numpy(Xtr).to(dev); yt = torch.from_numpy(ytr).long().to(dev)
    best, state, bad = -1, None, 0
    for ep in range(15 if a.smoke else 150):
        net.train()
        perm = tr_i[np.random.RandomState(seed + ep).permutation(len(tr_i))]
        for b in range(0, len(perm), 32):
            bi = perm[b:b + 32]
            if len(bi) < 2:
                continue
            opt.zero_grad(); lossf(net(Xt[bi]), yt[bi]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xt[va_i]).argmax(1).cpu().numpy()
        f1 = f1_score(ytr[va_i], pv, average="macro")
        if f1 > best + 1e-4:
            best, bad, state = f1, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.from_numpy(Xte).to(dev)), 1).cpu().numpy()


def select_genes(Xtr):
    return np.argsort(Xtr.var(0))[::-1][:a.ngenes]


def scores(y, P):
    yp = P.argmax(1)
    present = np.unique(y)
    return dict(acc=accuracy_score(y, yp), bacc=balanced_accuracy_score(y, yp),
                macro_f1=f1_score(y, yp, labels=present, average="macro", zero_division=0))


# ------------------------------------------------------------------ protocols
rows, pcls, preds = [], [], []
t0 = time.time()
for proto in a.protocols:
    for model in a.models:
        if proto.startswith("cv_"):
            X, y, ids = (M, yM, m_ids) if proto == "cv_mile" else (T, yT, t_ids)
            allP = []
            for r in range(a.repeats):
                n_split = 2 if a.smoke else 5
                skf = StratifiedKFold(n_splits=n_split, shuffle=True, random_state=1000 + r)
                P = np.zeros((len(y), K))
                for f, (tr, te) in enumerate(skf.split(X, y)):
                    g = select_genes(X[tr])
                    P[te] = fit_predict(model, X[tr][:, g], y[tr], X[te][:, g], seed=a.seed + 10 * r + f)
                s = scores(y, P); s.update(protocol=proto, model=model, repeat=r); rows.append(s)
                allP.append(P)
                for i, (pid, yt_) in enumerate(zip(ids, y)):
                    preds.append(dict(protocol=proto, model=model, repeat=r, id=pid, true=CLASSES[yt_],
                                      pred=CLASSES[P[i].argmax()]))
            Pm = np.mean(allP, 0)
            yfin = y
        else:
            (Xtr, ytr), (Xte, yte, ids) = ((M, yM), (T, yT, t_ids)) if proto == "mile2target" else ((T, yT), (M, yM, m_ids))
            g = select_genes(Xtr)
            Pm = fit_predict(model, Xtr[:, g], ytr, Xte[:, g], seed=a.seed)
            s = scores(yte, Pm)
            rng = np.random.RandomState(0)
            boots = [scores(yte[b], Pm[b]) for b in (rng.randint(0, len(yte), len(yte)) for _ in range(a.boot))]
            for k in ("acc", "bacc", "macro_f1"):
                v = np.array([d[k] for d in boots])
                s[f"{k}_ci_low"], s[f"{k}_ci_high"] = np.percentile(v, [2.5, 97.5])
            s.update(protocol=proto, model=model, repeat=-1); rows.append(s)
            for i, (pid, yt_) in enumerate(zip(ids, yte)):
                preds.append(dict(protocol=proto, model=model, repeat=-1, id=pid, true=CLASSES[yt_],
                                  pred=CLASSES[Pm[i].argmax()]))
            yfin = yte
        yp = Pm.argmax(1)
        cm = pd.DataFrame(confusion_matrix(yfin, yp, labels=range(K)), index=CLASSES, columns=CLASSES)
        cm.to_csv(os.path.join(od, f"confusion_{proto}_{model}.csv"))
        rec = recall_score(yfin, yp, labels=range(K), average=None, zero_division=0)
        for c, rcl in zip(CLASSES, rec):
            pcls.append(dict(protocol=proto, model=model, subtype=c, n=int((yfin == CLASSES.index(c)).sum()),
                             recall=rcl))
        last = rows[-1]
        print(f"  {proto:<12} {model:<6} bacc {last['bacc']:.3f}  macroF1 {last['macro_f1']:.3f}  "
              f"acc {last['acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

met = pd.DataFrame(rows); met.to_csv(os.path.join(od, "metrics.csv"), index=False)
pc = pd.DataFrame(pcls); pc.to_csv(os.path.join(od, "per_class.csv"), index=False)
pd.DataFrame(preds).to_csv(os.path.join(od, "predictions.csv"), index=False)

lines = [f"{os.path.basename(od)}  shared genes {len(common)}", counts.to_string(), ""]
for (proto, model), g in met.groupby(["protocol", "model"], sort=False):
    if proto.startswith("cv_"):
        lines.append(f"{proto:<12} {model:<6} " + "  ".join(f"{k} {g[k].mean():.3f}+-{g[k].std():.3f}" for k in ("bacc", "macro_f1", "acc")))
    else:
        r = g.iloc[0]
        lines.append(f"{proto:<12} {model:<6} " + "  ".join(
            f"{k} {r[k]:.3f} [{r[k + '_ci_low']:.3f}-{r[k + '_ci_high']:.3f}]" for k in ("bacc", "macro_f1", "acc")))
lines.append("\nRecall per subtype (CV: mean over repeats of the averaged prediction):")
lines.append(pc.pivot_table(index="subtype", columns=["protocol", "model"], values="recall").round(2).to_string())
open(os.path.join(od, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines) + f"\nSaved to {od}")
