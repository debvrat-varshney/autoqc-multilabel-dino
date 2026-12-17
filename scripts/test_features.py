import sys, numpy as np, cv2, json
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from features import extract
W="/data/shared/autoqc/claude_multilabel"
for sid in sys.argv[1:]:
    f,S,ms,b=extract(f"{W}/tci/{sid}.jpeg")
    v=S.copy()
    for x in b: v[:, max(0,int(x)-1):int(x)+1]=(255,0,0)
    cv2.imwrite(f"{W}/reports/debug_{sid}.png", cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
    print(sid, json.dumps({k:(round(v,4) if isinstance(v,float) else v) for k,v in f.items()}))
