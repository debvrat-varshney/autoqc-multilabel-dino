import sys, csv, os, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from localize import region_scores
from concurrent.futures import ProcessPoolExecutor
W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
jobs = [(r["scene_id"], f"{W}/tci/{r['scene_id']}.jpeg") for r in csv.DictReader(open(f"{D}/dataset_5class_60d_train.csv"))]
for s in ["val", "test"]: jobs += [(r["scene_id"], f"{W}/tci_holdout/{r['scene_id']}.jpeg") for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{s}.csv"))]
def one(j):
    sid, p = j; out = f"{W}/localization/{sid}.pkl"
    if not os.path.exists(out): pickle.dump(region_scores(p), open(out, "wb"))
    return sid
with ProcessPoolExecutor(7) as ex: done = list(ex.map(one, jobs))
print(len(jobs), "jobs,", len(done), "done")
