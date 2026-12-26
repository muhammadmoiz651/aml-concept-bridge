"""Save per-patient concept compositions of AML-Hehr (same detector as concept_bridge_v2.py)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

C = {"blast": ["MYO", "MOB"], "promyelocyte": ["PMO", "PMB"], "myelocyte": ["MYB", "MMZ"],
     "neutrophil": ["NGS", "NGB"], "monocyte": ["MON"], "eosinophil": ["EOS"], "basophil": ["BAS"],
     "lymphocyte": ["LYT", "LYA"], "erythroblast": ["EBO"]}
CN = list(C)
out = []
for bb in ["dinobloom_b", "dinov2_b"]:
    Xl = np.load(f"features_lmu/{bb}/feats.npy").astype(np.float32)
    il = pd.read_csv(f"features_lmu/{bb}/index.csv")
    c_of = {k: c for c, v in C.items() for k in v}
    keep = il.label.isin(c_of).to_numpy()
    y = il.label[keep].map(c_of).map(CN.index).to_numpy()
    sc = StandardScaler().fit(Xl[keep])
    gs = GridSearchCV(LogisticRegression(max_iter=3000, class_weight="balanced"), {"C": [0.01, 0.1, 1.0]},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy", n_jobs=-1)
    gs.fit(sc.transform(Xl[keep]), y)
    print(bb, "detector CV", round(gs.best_score_, 3))
    Xa = np.load(f"features_aml/{bb}/feats.npy").astype(np.float32)
    ia = pd.read_csv(f"features_aml/{bb}/index.csv")
    P = gs.best_estimator_.predict_proba(sc.transform(Xa))
    for s, i in sorted(ia.groupby("subject").indices.items()):
        out.append([bb, s, ia.label.iloc[i[0]], *np.round(P[i].mean(0), 6)])
pd.DataFrame(out, columns=["backbone", "patient", "label", *CN]).to_csv("image_compositions.csv", index=False)
print("saved image_compositions.csv", len(out), "rows")
