"""Run the frozen v1 model on the S3 TCIs listed in the val and test CSVs (predictions only)."""
import sys, os, csv, tempfile, warnings, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from predict import predict_jobs, resolve
W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
rows = []
for split in ["val", "test"]:
    for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{split}.csv")):
        u = r["uri"].rstrip("/"); base = u.split("/")[-1]
        rows.append(dict(scene_id=r["scene_id"], split=split, tci_path=f"{u}/{base.replace('_L2A', '_TCI.jpeg')}"))
meta = pd.DataFrame(rows)
with tempfile.TemporaryDirectory(dir=W) as tmp:
    jobs = []
    for _, r in meta.iterrows():
        path, _ = resolve(r.tci_path, tmp); jobs.append((path, r.scene_id))
    P = predict_jobs(jobs)
out = meta.set_index("scene_id").join(P)
out.insert(2, "predicted_labels", out[L].apply(lambda x: ";".join(l for l in L if x[l]) or "clean", axis=1))
out = out[["split", "tci_path", "predicted_labels"] + L + [f"p_{l}" for l in L]]
dst = f"{W}/reports/predictions_val_test.csv"; out.to_csv(dst)
print(dst, out.shape); print(out.groupby("split").predicted_labels.value_counts().to_string())
