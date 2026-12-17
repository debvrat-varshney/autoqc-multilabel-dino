"""Fit final per-label models on all 180 TRAIN images; thresholds + label-disagreement review from out-of-fold predictions."""
import numpy as np, pandas as pd, joblib, json, warnings, sys
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
exec(open("/data/shared/autoqc/claude_multilabel/scripts/train_cv.py").read().split("key = Y.apply")[0])  # reuse data loading + model defs
CHOICE = {"striping": "blend", "fpa_norm": "H", "flattening": "blend", "act_color_banding": "blend", "isofit_color": "blend"}
oof = np.load(f"{W}/reports/oof_preds.npy", allow_pickle=True).item()
OOF = pd.DataFrame({l: (oof["blend[H_lr_C0.02+E_lr_C0.02]"][l] if CHOICE[l] == "blend" else oof["H_lr_C0.02"][l]) for l in L}, index=Y.index)
summary, thr = [], {}
for l in L:
    p, r, t = precision_recall_curve(Y[l], OOF[l]); f1 = 2 * p * r / (p + r + 1e-9); i = int(np.nanargmax(f1[:-1]))
    thr[l] = float(t[i]); pred = OOF[l] >= thr[l]
    summary.append(dict(label=l, model=CHOICE[l], n_pos=int(Y[l].sum()), auc=roc_auc_score(Y[l], OOF[l]), ap=average_precision_score(Y[l], OOF[l]),
                        threshold=thr[l], precision=p[i], recall=r[i], f1=f1[i], predicted_pos=int(pred.sum())))
S = pd.DataFrame(summary).set_index("label"); print(S.round(3).to_string()); S.to_csv(f"{W}/reports/final_cv_summary.csv")
# fit final models on all train data
models = {}
for l in L:
    mh = lr(0.02).fit(Hs, Y[l]); me = lr_emb(0.02).fit(E, Y[l]) if CHOICE[l] == "blend" else None
    models[l] = dict(H=mh, E=me, kind=CHOICE[l], threshold=thr[l])
logcols = [c for c in H.columns if not np.allclose(Hs[c].fillna(0).values, H[c].fillna(0).values)]
joblib.dump(dict(models=models, labels=L, h_columns=list(H.columns), log_columns=logcols, embed="dinov2s(global518 + fullres224x24 + quarter224x12; CLS+meanpatch)",
                 trained_on="dataset_5class_60d_train.csv (180 images)"), f"{W}/models/tci_multilabel_v1.joblib")
print("log-transformed columns:", len(logcols))
# label disagreement review (out-of-fold)
rev = OOF.add_prefix("p_").join(Y)
rows = []
for l in L:
    for sid, rr in rev.iterrows():
        if rr[l] == 0 and rr["p_" + l] >= max(thr[l], 0.5) * 1.0: rows.append((l, sid, "possible MISSING label", rr["p_" + l]))
        if rr[l] == 1 and rr["p_" + l] < min(0.2, thr[l] / 2): rows.append((l, sid, "possible WRONG label", rr["p_" + l]))
R = pd.DataFrame(rows, columns=["label", "scene_id", "flag", "oof_prob"]).sort_values(["label", "flag", "oof_prob"], ascending=[True, True, False])
R.to_csv(f"{W}/reports/label_review.csv", index=False); rev.to_csv(f"{W}/reports/oof_predictions_train.csv")
print(R.groupby(["label", "flag"]).size().to_string())
