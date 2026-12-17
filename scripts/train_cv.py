"""Compare per-label classifiers with repeated stratified 5-fold CV on the TRAIN split only."""
import numpy as np, pandas as pd, json, warnings
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
meta = pd.read_csv(f"{D}/dataset_5class_60d_train.csv", dtype=str).set_index("scene_id")
Y = meta[L].astype(int)
H = pd.read_csv(f"{W}/features/handcrafted_train.csv", index_col=0).drop(columns=["seconds", "full_w", "full_h"]).loc[Y.index]
for c in ["fpa_chroma_ratio", "fpa_gray_ratio"]: H[c] = H[c].fillna(1.0)          # no seam -> no step
for c in ["fpa_seam_chroma_max", "fpa_seam_gray_max", "fpa_seam_consist_max", "nccm_chroma_spread"]: H[c] = H[c].fillna(0.0)
z = np.load(f"{W}/features/dinov2s_train.npz"); E = pd.DataFrame(z["emb"], index=z["ids"]).loc[Y.index]
# signed log for heavy-tailed ratio features
Hs = H.copy()
for c in Hs.columns:
    v = Hs[c].astype(float)
    if v.max() > 20 * max(v.median(), 1e-6) and (v >= 0).all(): Hs[c] = np.log1p(v)

def lr(C): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
def lr_emb(C): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), PCA(48, random_state=0), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
def hgb(): return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=8, l2_regularization=1.0, class_weight="balanced", random_state=0)
def lr_l1(C): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, penalty="l1", solver="liblinear", class_weight="balanced", max_iter=5000))
MODELS = {"H_lr_C0.02": (Hs, lambda: lr(0.02)), "H_lr_C0.05": (Hs, lambda: lr(0.05)), "H_l1_C0.1": (Hs, lambda: lr_l1(0.1)), "H_hgb": (H, hgb),
          "E_lr_C0.02": (E, lambda: lr_emb(0.02))}
key = Y.apply(lambda r: next((l for l in ["isofit_color", "fpa_norm", "act_color_banding", "flattening", "striping"] if r[l]), "clean"), axis=1)
R = 5; oof = {m: {l: np.zeros((R, len(Y))) for l in L} for m in MODELS}
for rep in range(R):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(Y, key):
        for m, (X, mk) in MODELS.items():
            for l in L:
                clf = mk().fit(X.iloc[tr], Y[l].iloc[tr]); oof[m][l][rep, te] = clf.predict_proba(X.iloc[te])[:, 1]
# blends of the hand-crafted and embedding views
for a, b in [("H_lr_C0.02", "E_lr_C0.02"), ("H_lr_C0.05", "E_lr_C0.02"), ("H_l1_C0.1", "E_lr_C0.02"), ("H_hgb", "E_lr_C0.02")]:
    oof[f"blend[{a}+{b}]"] = {l: (oof[a][l] + oof[b][l]) / 2 for l in L}
rows = []
for m in oof:
    for l in L:
        aucs = [roc_auc_score(Y[l], oof[m][l][r]) for r in range(R)]; aps = [average_precision_score(Y[l], oof[m][l][r]) for r in range(R)]
        rows.append(dict(model=m, label=l, auc=np.mean(aucs), auc_sd=np.std(aucs), ap=np.mean(aps), prevalence=Y[l].mean()))
res = pd.DataFrame(rows); res.to_csv(f"{W}/reports/cv_results.csv", index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
print("ROC-AUC (mean of 5 repeats)"); print(res.pivot(index="model", columns="label", values="auc").round(3)[L].assign(macro=lambda d: d.mean(1)).sort_values("macro", ascending=False).to_string())
print(); print("Average precision"); print(res.pivot(index="model", columns="label", values="ap").round(3)[L].to_string())
print("prevalence:", Y.mean().round(3).to_dict())
np.save(f"{W}/reports/oof_preds.npy", {m: {l: v.mean(0) for l, v in d.items()} for m, d in oof.items()}, allow_pickle=True)
