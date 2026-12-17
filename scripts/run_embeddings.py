"""DINOv2-S embeddings of rotated (sensor-frame) TCIs at 3 scales: whole scene, full-res tiles, 1/4-res tiles."""
import sys, csv, zlib, numpy as np, cv2, torch, timm
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/scripts")
from geometry import valid_mask, estimate_angle, rotate
from concurrent.futures import ProcessPoolExecutor
W="/data/shared/autoqc/claude_multilabel"; D="/data/shared/autoqc/claude_multilabel/data"
split = sys.argv[1] if len(sys.argv) > 1 else "train"
assert split == "train", "only the train split is used for now"
ids=[r["scene_id"] for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{split}.csv"))]

def tiles(img, m, size, n, rng):
    H, Wd = m.shape; c = []
    for r in range(0, H - size, size // 2):
        for x in range(0, Wd - size, size // 2):
            if m[r:r+size:8, x:x+size:8].all(): c.append((r, x))
    if not c: return np.zeros((0, size, size, 3), np.uint8)
    sel = rng.choice(len(c), min(n, len(c)), replace=False)
    return np.stack([img[c[i][0]:c[i][0]+size, c[i][1]:c[i][1]+size] for i in sel])

def views(sid):
    rng = np.random.default_rng(zlib.crc32(sid.encode()))
    rgb = cv2.cvtColor(cv2.imread(f"{W}/tci/{sid}.jpeg"), cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (rgb.shape[1]//8, rgb.shape[0]//8), interpolation=cv2.INTER_AREA)
    ang = estimate_angle(valid_mask(small))
    rot, _ = rotate(rgb, ang); del rgb
    m = cv2.erode((rot.max(2) > 8).astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
    ys, xs = np.where(m[::8, ::8]); rot = rot[ys.min()*8:ys.max()*8+8, xs.min()*8:xs.max()*8+8]; m = m[ys.min()*8:ys.max()*8+8, xs.min()*8:xs.max()*8+8]
    full_t = tiles(rot, m, 224, 24, rng)
    q = cv2.resize(rot, (rot.shape[1]//4, rot.shape[0]//4), interpolation=cv2.INTER_AREA)
    mq = cv2.resize(m.astype(np.uint8), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    quar_t = tiles(q, mq, 224, 12, rng)
    g = cv2.resize(rot, (rot.shape[1]//8, rot.shape[0]//8), interpolation=cv2.INTER_AREA)
    s = 518 / max(g.shape[:2]); g = cv2.resize(g, (max(1, int(g.shape[1]*s)), max(1, int(g.shape[0]*s))), interpolation=cv2.INTER_AREA)
    glob = np.zeros((518, 518, 3), np.uint8); y0, x0 = (518-g.shape[0])//2, (518-g.shape[1])//2; glob[y0:y0+g.shape[0], x0:x0+g.shape[1]] = g
    return sid, glob, full_t, quar_t

torch.set_num_threads(8)
m224 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).eval()
m518 = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=518).eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def emb(model, arr):
    if len(arr) == 0: return np.full(768, np.nan, np.float32)
    x = (torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255 - mean) / std
    with torch.no_grad(): t = model.forward_features(x)
    e = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)        # CLS + mean patch token
    return e.mean(0).numpy()
out = {}
with ProcessPoolExecutor(5) as ex:
    for i, (sid, glob, ft, qt) in enumerate(ex.map(views, ids)):
        out[sid] = np.concatenate([emb(m518, glob[None]), emb(m224, ft), emb(m224, qt)])
        if i % 30 == 0: print(i, sid, len(ft), len(qt), flush=True)
E = np.stack([out[s] for s in ids]); np.savez(f"{W}/features/dinov2s_{split}.npz", ids=np.array(ids), emb=E)
print("saved", E.shape, "NaN rows:", int(np.isnan(E).any(1).sum()))
