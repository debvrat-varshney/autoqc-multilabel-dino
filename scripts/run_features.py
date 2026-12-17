import sys, csv, json, numpy as np, pandas as pd, traceback
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from features import extract
from concurrent.futures import ProcessPoolExecutor
W="/data/shared/autoqc/claude_multilabel"; D="/data/shared/autoqc/claude_multilabel/data"
ids=[r["scene_id"] for r in csv.DictReader(open(f"{D}/dataset_5class_60d_train.csv"))]
def one(sid):
    try: f,_,_,_=extract(f"{W}/tci/{sid}.jpeg", cache=f"{W}/features/cache/{sid}.npz"); f["scene_id"]=sid; return f
    except Exception: return {"scene_id":sid,"error":traceback.format_exc()[-400:]}
with ProcessPoolExecutor(7) as ex: res=list(ex.map(one, ids))
df=pd.DataFrame(res).set_index("scene_id"); df.to_csv(f"{W}/features/handcrafted_train.csv")
print(df.shape, "errors:", df["error"].notna().sum() if "error" in df else 0, "| mean sec/img", round(df["seconds"].mean(),1))
if "error" in df: print(df["error"].dropna().head(3).to_string())
na=df.isna().mean(); print("features with >10% NaN:", na[na>0.1].round(2).to_dict())
