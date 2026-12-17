"""Recompute low-res features from the cached rotated 1/8-res images, merge into handcrafted_train.csv."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from features import lowtex_feats
from concurrent.futures import ProcessPoolExecutor
W = "/data/shared/autoqc/claude_multilabel"
H = pd.read_csv(f"{W}/features/handcrafted_train.csv", index_col=0)
def one(sid):
    z = np.load(f"{W}/features/cache/{sid}.npz"); f = lowtex_feats(z["S"], z["ms"], list(z["bounds"])); f["scene_id"] = sid; return f
with ProcessPoolExecutor(12) as ex: new = pd.DataFrame(list(ex.map(one, H.index))).set_index("scene_id")
H = H.drop(columns=[c for c in new.columns if c in H.columns]).join(new); H.to_csv(f"{W}/features/handcrafted_train.csv")
print(H.shape)
