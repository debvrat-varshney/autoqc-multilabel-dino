"""Score reports/predictions_val_test.csv against the val/test labels (frozen v1 model, thresholds from train CV)."""
import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score
W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
P = pd.read_csv(f"{W}/reports/predictions_val_test.csv", index_col=0)
Y = pd.concat([pd.read_csv(f"{D}/dataset_5class_60d_{s}.csv", dtype=str).set_index("scene_id")[L].astype(int) for s in ["val", "test"]]).loc[P.index]
assert len(Y) == 120
cv = pd.read_csv(f"{W}/reports/final_cv_summary.csv", index_col=0)
rng = np.random.default_rng(0)
def ci(y, p, fn, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(fn(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)
rows = []
for split in ["val", "test", "val+test"]:
    m = P.split.isin(["val", "test"] if split == "val+test" else [split]).values
    for l in L:
        y, p, yh = Y[l].values[m], P[f"p_{l}"].values[m], P[l].values[m]
        lo, hi = ci(y, p, roc_auc_score)
        rows.append(dict(split=split, label=l, n=int(m.sum()), n_pos=int(y.sum()), predicted_pos=int(yh.sum()),
                         auc=roc_auc_score(y, p), auc_lo=lo, auc_hi=hi, ap=average_precision_score(y, p), prevalence=y.mean(),
                         precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0),
                         tp=int((y & yh).sum()), fp=int(((1 - y) & yh).sum()), fn=int((y & (1 - yh)).sum()), tn=int(((1 - y) & (1 - yh)).sum()),
                         cv_auc=cv.loc[l, "auc"], cv_ap=cv.loc[l, "ap"], threshold=cv.loc[l, "threshold"]))
R = pd.DataFrame(rows); R.to_csv(f"{W}/reports/val_test_metrics.csv", index=False)
img = []
for split in ["val", "test", "val+test"]:
    m = P.split.isin(["val", "test"] if split == "val+test" else [split]).values
    y, yh = Y.values[m], P[L].values[m]; anyy, anyh = y.any(1), yh.any(1); anyp = P[[f"p_{l}" for l in L]].values[m].max(1)
    img.append(dict(split=split, n=int(m.sum()), exact_match=float((y == yh).all(1).mean()), hamming_acc=float((y == yh).mean()),
                    any_auc=roc_auc_score(anyy, anyp), any_recall=float(anyh[anyy].mean()), clean_flagged=float(anyh[~anyy].mean()),
                    n_clean=int((~anyy).sum()), macro_auc=float(R[R.split == split].auc.mean()), macro_f1=float(R[R.split == split].f1.mean())))
I = pd.DataFrame(img); I.to_csv(f"{W}/reports/val_test_image_level.csv", index=False)
# per-image comparison (true vs predicted) for the report appendix
cmp = P[["split", "predicted_labels"]].copy()
cmp.insert(1, "true_labels", Y.apply(lambda x: ";".join(l for l in L if x[l]) or "clean", axis=1))
cmp["errors"] = [";".join([("+" if P.loc[i, l] and not Y.loc[i, l] else "-") + l for l in L if P.loc[i, l] != Y.loc[i, l]]) for i in P.index]
cmp.to_csv(f"{W}/reports/val_test_per_image.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(3).to_string(index=False)); print(); print(I.round(3).to_string(index=False))
