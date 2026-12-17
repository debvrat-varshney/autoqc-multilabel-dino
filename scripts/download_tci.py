import csv, os, sys, boto3
from concurrent.futures import ThreadPoolExecutor
D="/data/shared/autoqc/claude_multilabel/data"; OUT="/data/shared/autoqc/claude_multilabel/tci"
s3=boto3.client("s3",region_name="us-east-2")
jobs=[]
for s in ["train","val","test"]:
    for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{s}.csv")):
        u=r["uri"].rstrip("/"); b,k=u[5:].split("/",1); base=k.split("/")[-1]
        jobs.append((r["scene_id"], b, f"{k}/{base.replace('_L2A','_TCI.jpeg')}"))
def get(j):
    sid,b,k=j; dst=f"{OUT}/{sid}.jpeg"
    if os.path.exists(dst): return sid,"exists"
    try: s3.download_file(b,k,dst+".part"); os.rename(dst+".part",dst); return sid,"ok"
    except Exception as e: return sid,f"FAIL {k} {e}"
with ThreadPoolExecutor(16) as ex: res=list(ex.map(get,jobs))
bad=[r for r in res if not r[1] in ("ok","exists")]
print(len(res),"jobs,",len(bad),"failed"); [print(*b) for b in bad]
