import sys, csv, json, numpy as np, cv2
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from geometry import *
from concurrent.futures import ProcessPoolExecutor
W="/data/shared/autoqc/claude_multilabel"; D="/data/shared/autoqc/claude_multilabel/data"
rows=list(csv.DictReader(open(f"{D}/dataset_5class_60d_train.csv")))
def one(sid):
    rgb,(fw,fh)=load_small(f"{W}/tci/{sid}.jpeg"); m=valid_mask(rgb)
    a=estimate_angle(m); mr,_=rotate(m,a,cv2.INTER_NEAREST); a2=estimate_angle(mr)
    s,(x0,x1)=seams(mr); f=fw/rgb.shape[1]
    return sid,dict(angle=a,residual=a2,seams_small=s,x0=x0,x1=x1,scale=f,width_small=x1-x0,n_seams=len(s),
                    seam_frac=[round((x-x0)/(x1-x0),3) for x in s])
with ProcessPoolExecutor(12) as ex: G=dict(ex.map(one,[r["scene_id"] for r in rows]))
json.dump(G,open(f"{W}/features/geometry_train.json","w"),indent=1)
a=np.array([g["angle"] for g in G.values()]); r=np.array([g["residual"] for g in G.values()])
print("angle deg: min %.2f median %.2f max %.2f | residual after rotation: max abs %.3f"%(a.min(),np.median(a),a.max(),np.abs(r).max()))
from collections import Counter
print("n_seams:",sorted(Counter(g["n_seams"] for g in G.values()).items()))
print("seam fractions sample:",[g["seam_frac"] for g in list(G.values())[:12]])
