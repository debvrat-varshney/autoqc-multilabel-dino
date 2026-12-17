"""Predict TCI artifact labels.
Usage (inside the phsicor_random container):
  python3 predict.py OUT.csv  <tci.jpeg | s3://.../X_TCI.jpeg | s3://.../X_L2A (product folder)> ...
"""
import sys, os, tempfile, warnings, numpy as np, pandas as pd, joblib, boto3
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from features import extract
from embed import views, Embedder
from concurrent.futures import ProcessPoolExecutor
MODEL = os.path.join(HERE, "..", "models", "tci_multilabel_v1.joblib")

def resolve(src, tmp):
    if not src.startswith("s3://"): return src, os.path.splitext(os.path.basename(src))[0].replace("_TCI", "")
    b, k = src[5:].split("/", 1); k = k.rstrip("/")
    if not k.endswith(".jpeg"): base = k.split("/")[-1]; k = f"{k}/{base.replace('_L2A', '_TCI.jpeg')}"
    dst = os.path.join(tmp, os.path.basename(k)); boto3.client("s3", region_name="us-east-2").download_file(b, k, dst)
    return dst, os.path.basename(k).replace("_TCI.jpeg", "")

def work(args):
    path, key = args; f, _, _, _ = extract(path); return key, f, views(path, key)

def predict_jobs(jobs, workers=5):
    """jobs: list of (local_tci_path, key). Returns DataFrame of probabilities + thresholded labels."""
    B = joblib.load(MODEL); L = B["labels"]
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex: res = list(ex.map(work, jobs))
    emb = Embedder(); keys = [k for k, _, _ in res]
    H = pd.DataFrame([f for _, f, _ in res], index=keys).reindex(columns=B["h_columns"])
    for c in ["fpa_chroma_ratio", "fpa_gray_ratio"]: H[c] = H[c].fillna(1.0)
    for c in ["fpa_seam_chroma_max", "fpa_seam_gray_max", "fpa_seam_consist_max", "nccm_chroma_spread"]: H[c] = H[c].fillna(0.0)
    for c in B["log_columns"]: H[c] = np.log1p(H[c])
    E = pd.DataFrame(np.stack([emb(*v) for _, _, v in res]), index=keys)
    out_df = pd.DataFrame(index=keys)
    for l in L:
        M = B["models"][l]; p = M["H"].predict_proba(H)[:, 1]
        if M["kind"] == "blend": p = (p + M["E"].predict_proba(E)[:, 1]) / 2
        out_df[f"p_{l}"] = p.round(4); out_df[l] = (p >= M["threshold"]).astype(int)
    out_df.index.name = "image"; return out_df

def main(out, srcs):
    with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "..")) as tmp:
        out_df = predict_jobs([resolve(s, tmp) for s in srcs])
    out_df.to_csv(out); print(out_df.to_string())

if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
