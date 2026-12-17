"""Per-image val/test report: TCI with artifact bounding boxes, predicted vs ground-truth labels.

Boxes come from scripts/localize.py region maps (heuristic, separate from the classifier). Region thresholds =
99th percentile of the same region score over the 60 clean TRAIN images; no val/test data is used to set them.
Boxes are drawn only for labels the classifier predicts. Solid box = region above the clean-image baseline;
dashed box = no region above baseline, strongest region shown.
"""
import csv, pickle, json, numpy as np, cv2, joblib, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score

W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
OUT = f"{W}/report_val_test/TCI_multilabel_v1_val_test_per_image.pdf"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
COL = {"striping": "#D55E00", "fpa_norm": "#F0E442", "flattening": "#56B4E9", "act_color_banding": "#CC79A7", "isofit_color": "#009E73"}
SHORT = {"striping": "STR", "fpa_norm": "FPA", "flattening": "FLAT", "act_color_banding": "BAND", "isofit_color": "ISO"}
ld = lambda s: pickle.load(open(f"{W}/localization/{s}.pkl", "rb"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

# ------------------------------------------------------------------ data
def read(split): return list(csv.DictReader(open(f"{D}/dataset_5class_60d_{split}.csv")))
train = read("train"); hold = [(r, "val") for r in read("val")] + [(r, "test") for r in read("test")]
pred = {r["scene_id"]: r for r in csv.DictReader(open(f"{W}/reports/predictions_val_test.csv"))}
model = joblib.load(f"{W}/models/tci_multilabel_v1.joblib"); THR = {l: model["models"][l]["threshold"] for l in L}

# ------------------------------------------------------------------ per-image region statistics used for thresholds
def flat_nccm(d):
    """persistent across-track slope per NCCM = |median of the signed per-window slopes|."""
    F = d["flattening"]
    return np.array([abs(np.nanmedian(F[:, k])) if np.isfinite(F[:, k]).sum() >= 3 else np.nan for k in range(F.shape[1])])

def cells(d, key):
    if key == "flat_nccm": return flat_nccm(d)
    if key == "fpa_seam": return np.array([np.nanmedian(d["fpa_norm"][:, k]) if np.isfinite(d["fpa_norm"][:, k]).sum() >= 3 else np.nan for k in range(d["fpa_norm"].shape[1])])
    return np.asarray(d[key], float).ravel()

KEYS = ["striping", "fpa_norm", "fpa_seam", "flat_nccm", "act_color_banding", "isofit_red", "isofit_sat"]
clean = [r["scene_id"] for r in train if all(r[l] == "0" for l in L)]
TH = {}
for k in KEYS:
    v = np.concatenate([cells(ld(s), k) for s in clean]); v = v[np.isfinite(v)]; TH[k] = float(np.percentile(v, 99))

def img_score(d, lab):
    """image-level summary of the region map (max cell / baseline) - only used for the detector sanity check."""
    k = {"striping": "striping", "fpa_norm": "fpa_seam", "flattening": "flat_nccm", "act_color_banding": "act_color_banding", "isofit_color": "isofit_red"}[lab]
    v = cells(d, k); return float(np.nanmax(v) / TH[k]) if np.isfinite(v).any() else 0.0

def sanity(rows):
    out = {}
    for lab in L:
        y = np.array([int(r[lab]) for r in rows]); s = np.array([img_score(ld(r["scene_id"]), lab) for r in rows])
        out[lab] = (roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan, int(y.sum()), int(((s > 1) & (y == 1)).sum()), int(((s > 1) & (y == 0)).sum()), int((y == 0).sum()))
    return out

# ------------------------------------------------------------------ boxes (rotated-crop full-res frame: x0, y0, x1, y1)
def runs(flags, gap=1, minlen=1):
    idx = np.where(flags)[0]; out = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1: out[-1][1] = i
        else: out.append([i, i])
    return [(a, b) for a, b in out if b - a + 1 >= minlen]

def boxes_for(d, lab):
    """returns list of (rect, strong:bool, note)."""
    H, Wd = d["shape"]; bf = d["bounds_full"]; sx0, sx1 = d["swath_full"]
    if lab == "striping":
        S = d["striping"]; t = d["tile"]; m = np.nan_to_num(S, nan=-1) > TH["striping"]
        if m.any():
            lab_, n = cc_label(m, structure=np.ones((3, 3)))
            comps = sorted([(np.nanmax(S[lab_ == i]), i) for i in range(1, n + 1)], reverse=True)[:5]
            out = []
            for sc, i in comps:
                ys, xs = np.where(lab_ == i); vert = d["striping_vertical"][lab_ == i].mean() >= 0.5
                out.append(((xs.min() * t, ys.min() * t, (xs.max() + 1) * t, (ys.max() + 1) * t), True,
                            f"{len(ys)} tile(s), {'vertical' if vert else 'horizontal'} stripes, persistence {sc:.2f} (baseline {TH['striping']:.2f})"))
            return out
        i, j = np.unravel_index(np.nanargmax(S), S.shape)
        return [((j * t, i * t, (j + 1) * t, (i + 1) * t), False, f"strongest tile, persistence {S[i, j]:.2f} < baseline {TH['striping']:.2f}")]
    if lab == "fpa_norm":
        F = d["fpa_norm"]; b = d["blk"]; sx = d["seams_full"]
        if not sx: return []
        seam = cells(d, "fpa_seam"); out = []
        for k in np.argsort(-np.nan_to_num(seam, nan=-1)):
            if not (seam[k] > TH["fpa_seam"]): continue
            for a, e in runs(np.nan_to_num(F[:, k]) > TH["fpa_norm"], gap=2, minlen=2):
                out.append(((sx[k] - 320, a * b, sx[k] + 320, (e + 1) * b), True,
                            f"seam {k + 1}/{len(sx)}: step {np.nanmedian(F[a:e + 1, k]):.1f}x control (seam median {seam[k]:.1f}x, baseline {TH['fpa_seam']:.1f}x)"))
            if not any(o[2].startswith(f"seam {k + 1}/") for o in out):
                ok = np.where(np.isfinite(F[:, k]))[0]
                out.append(((sx[k] - 320, ok.min() * b, sx[k] + 320, (ok.max() + 1) * b), True, f"seam {k + 1}/{len(sx)}: median step {seam[k]:.1f}x control (baseline {TH['fpa_seam']:.1f}x)"))
        if out: return out[:4]
        k = int(np.nanargmax(np.nan_to_num(seam, nan=-1))); ok = np.where(np.isfinite(F[:, k]))[0]
        if not len(ok): return []
        return [((sx[k] - 320, ok.min() * b, sx[k] + 320, (ok.max() + 1) * b), False, f"seam {k + 1}/{len(sx)}: strongest seam, median step {seam[k]:.1f}x control < baseline {TH['fpa_seam']:.1f}x")]
    if lab == "flattening":
        F = d["flattening"]; w = d["win"]; nn = flat_nccm(d); out = []
        if not np.isfinite(nn).any(): return []
        for k in np.argsort(-np.nan_to_num(nn, nan=-1)):
            if not (nn[k] > TH["flat_nccm"]): continue
            sgn = np.sign(np.nanmedian(F[:, k]))
            rr = runs(np.nan_to_num(F[:, k] * sgn) > TH["flat_nccm"] / 2, gap=1, minlen=2) or [tuple(np.where(np.isfinite(F[:, k]))[0][[0, -1]])]
            for a, e in rr:
                out.append(((bf[k], a * w, bf[k + 1], (e + 1) * w), True,
                            f"NCCM {k + 1}/{len(nn)}: brightness {'rises' if sgn > 0 else 'falls'} across-track by {200 * nn[k]:.0f}% of mean (baseline {200 * TH['flat_nccm']:.0f}%)"))
        if out: return out[:4]
        k = int(np.nanargmax(nn)); ok = np.where(np.isfinite(F[:, k]))[0]
        return [((bf[k], ok.min() * w, bf[k + 1], (ok.max() + 1) * w), False, f"NCCM {k + 1}/{len(nn)}: strongest trend {200 * nn[k]:.0f}% < baseline {200 * TH['flat_nccm']:.0f}%")]
    if lab == "act_color_banding":
        B = d["act_color_banding"]; w = d["win"]
        if not np.isfinite(B).any(): return []
        m = np.nan_to_num(B) > TH["act_color_banding"]; out = []
        for a, e in runs(m.any(1), gap=1):
            ks = np.where(m[a:e + 1].any(0))[0]
            out.append(((bf[ks.min()], a * w, bf[ks.max() + 1], (e + 1) * w), True,
                        f"along-track colour bands, NCCM {ks.min() + 1}-{ks.max() + 1}, amplitude {np.nanmax(B[a:e + 1]) / TH['act_color_banding']:.1f}x baseline"))
        if out: return sorted(out, key=lambda o: -(o[0][3] - o[0][1]))[:4]
        i, k = np.unravel_index(np.nanargmax(B), B.shape)
        return [((sx0, i * w, sx1, (i + 1) * w), False, f"strongest band window, amplitude {B[i, k] / TH['act_color_banding']:.2f}x baseline")]
    if lab == "isofit_color":
        R = d["isofit_red"]; t = d["tile"]
        ok = np.where(np.isfinite(R)); out = [((sx0, ok[0].min() * t, sx1, (ok[0].max() + 1) * t), True, "scene-wide colour effect: full footprint")]
        m = np.nan_to_num(R) > TH["isofit_red"]
        if m.any():
            lab_, n = cc_label(m, structure=np.ones((3, 3)))
            for sc, i in sorted([(np.nanmax(R[lab_ == i]), i) for i in range(1, n + 1)], reverse=True)[:3]:
                ys, xs = np.where(lab_ == i)
                out.append(((xs.min() * t, ys.min() * t, (xs.max() + 1) * t, (ys.max() + 1) * t), True,
                            f"{len(ys)} tile(s) with raised red floor (p5 {sc:.0f} DN, baseline {TH['isofit_red']:.0f})"))
        else:
            out[0] = (out[0][0], False, f"scene-wide colour effect: full footprint (no tile above red-floor baseline {TH['isofit_red']:.0f} DN)")
        return out
    return []

def to_orig(d, rect, scale):
    x0, y0, x1, y1 = rect; cx, cy = d["crop"]
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) + [cx, cy]
    Mi = cv2.invertAffineTransform(np.asarray(d["M"], float))
    return (pts @ Mi[:, :2].T + Mi[:, 2]) * scale

# ------------------------------------------------------------------ pages
A4L = (11.69, 8.27)

def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=A4L); fig.text(0.05, 0.93, title, fontsize=16, weight="bold")
    y = 0.87
    for kind, body in blocks:
        if kind == "h": fig.text(0.05, y, body, fontsize=11.5, weight="bold"); y -= 0.035
        elif kind == "p":
            for line in textwrap.wrap(body, 150): fig.text(0.05, y, line, fontsize=9); y -= 0.026
            y -= 0.012
        elif kind == "table":
            hdr, rows, widths = body; x = 0.05
            for h, wd in zip(hdr, widths): fig.text(x, y, h, fontsize=8.5, weight="bold"); x += wd
            y -= 0.026
            for r in rows:
                x = 0.05
                for c, wd in zip(r, widths): fig.text(x, y, str(c), fontsize=8.5, family="DejaVu Sans Mono" if c and str(c)[:1].isdigit() else None); x += wd
                y -= 0.024
            y -= 0.015
    pdf.savefig(fig); plt.close(fig)

def index_pages(pdf, items):
    per = 30
    for p0 in range(0, len(items), per):
        fig = plt.figure(figsize=A4L); fig.text(0.05, 0.94, f"Index ({p0 + 1}-{min(p0 + per, len(items))} of {len(items)})", fontsize=14, weight="bold")
        xs = [0.05, 0.09, 0.22, 0.27, 0.52, 0.77]; y = 0.89
        for x, h in zip(xs, ["page", "scene", "split", "ground truth", "predicted", "errors (+FP / -FN)"]): fig.text(x, y, h, fontsize=8.5, weight="bold")
        y -= 0.026
        for it in items[p0:p0 + per]:
            vals = [str(it["page"]), it["sid"], it["split"], it["gt_s"], it["pr_s"], it["err"] or "-"]
            for x, v in zip(xs, vals): fig.text(x, y, v, fontsize=7.8, color="#B00020" if (x == xs[-1] and it["err"]) else "black")
            y -= 0.027
        pdf.savefig(fig); plt.close(fig)

def image_page(pdf, it, n_total):
    r, d = it["row"], it["d"]; sid = it["sid"]
    img = cv2.imread(f"{W}/tci_holdout/{sid}.jpeg", cv2.IMREAD_REDUCED_COLOR_4)[..., ::-1]
    W0, H0 = d["orig"]; scale = img.shape[1] / W0
    fig = plt.figure(figsize=A4L)
    ax = fig.add_axes([0.01, 0.02, 0.62, 0.93]); ax.imshow(img); ax.set_axis_off()
    ax.set_title(f"{sid}   ({it['split']})", fontsize=12, weight="bold", loc="left")
    stroke = [pe.Stroke(linewidth=3.6, foreground="black"), pe.Normal()]
    notes = []
    for lab in L:
        if lab not in it["pred"]: continue
        for n_, (rect, strong, note) in enumerate(boxes_for(d, lab)):
            P = to_orig(d, rect, scale)
            poly = Polygon(P, closed=True, fill=False, edgecolor=COL[lab], lw=2.0, ls="-" if strong else (0, (4, 3)))
            poly.set_path_effects(stroke); ax.add_patch(poly)
            tag = f"{SHORT[lab]}{n_ + 1}"; tx, ty = P[np.argmin(P[:, 0] + P[:, 1])]
            ax.text(tx + 4, ty + 4, tag, color="black", fontsize=7.5, weight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", fc=COL[lab], ec="black", lw=0.6))
            notes.append((lab, tag, strong, note))
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    # ---- right panel
    x0 = 0.655; y = 0.93
    fig.text(x0, y, f"page {it['page']} / {n_total}", fontsize=8, color="0.4"); y -= 0.035
    fig.text(x0, y, "Ground truth (QC):", weight="bold"); fig.text(x0 + 0.125, y, it["gt_s"]); y -= 0.03
    fig.text(x0, y, "Predicted:", weight="bold"); fig.text(x0 + 0.125, y, it["pr_s"]); y -= 0.03
    fig.text(x0, y, "Errors:", weight="bold"); fig.text(x0 + 0.125, y, it["err"] or "none", color="#B00020" if it["err"] else "#1B7837"); y -= 0.045
    hdr = ["label", "p", "thr", "pred", "GT", "outcome"]; xs = [x0, x0 + 0.13, x0 + 0.17, x0 + 0.21, x0 + 0.25, x0 + 0.285]
    for x, h in zip(xs, hdr): fig.text(x, y, h, weight="bold", fontsize=8.5)
    y -= 0.027
    for lab in L:
        p = float(pred[sid][f"p_{lab}"]); pr = int(pred[sid][lab]); gt = int(r[lab])
        oc = {(1, 1): "TP", (1, 0): "FP", (0, 1): "FN", (0, 0): "TN"}[(pr, gt)]
        occ = {"TP": "#1B7837", "TN": "0.45", "FP": "#B00020", "FN": "#B00020"}[oc]
        fig.patches.append(matplotlib.patches.Rectangle((x0 - 0.012, y - 0.002), 0.008, 0.014, transform=fig.transFigure, color=COL[lab], ec="black", lw=0.4))
        for x, v, c in zip(xs, [lab, f"{p:.2f}", f"{THR[lab]:.2f}", str(pr), str(gt), oc], ["black"] * 5 + [occ]):
            fig.text(x, y, v, fontsize=8.5, color=c, weight="bold" if x == xs[-1] and oc in ("FP", "FN") else "normal")
        y -= 0.026
    y -= 0.02
    fig.text(x0, y, "Boxes (predicted labels only)", weight="bold"); y -= 0.028
    if not notes:
        fig.text(x0, y, "No artifact predicted - no boxes.", fontsize=8.5); y -= 0.026
    for lab, tag, strong, note in notes:
        lines = textwrap.wrap(f"{tag} {'' if strong else '(dashed, weak) '}{note}", 62)
        for li, line in enumerate(lines):
            fig.text(x0 + (0 if li == 0 else 0.03), y, line, fontsize=7.6, color="black"); y -= 0.022
        if y < 0.12: fig.text(x0, y, "...", fontsize=8); break
    fns = [l for l in L if int(r[l]) == 1 and l not in it["pred"]]
    if fns:
        y -= 0.01
        for line in textwrap.wrap("Missed (FN, no box): " + ", ".join(fns), 62): fig.text(x0, y, line, fontsize=7.6, color="#B00020"); y -= 0.022
    # legend
    hand = [Line2D([], [], color=COL[l], lw=2.2, path_effects=stroke, label=f"{SHORT[l]} {l}") for l in L]
    hand += [Line2D([], [], color="0.3", lw=1.6, label="solid: above clean baseline"), Line2D([], [], color="0.3", lw=1.6, ls=(0, (4, 3)), label="dashed: strongest, below baseline")]
    fig.legend(handles=hand, loc="lower left", bbox_to_anchor=(x0 - 0.01, 0.015), fontsize=7.3, ncol=2, frameon=False)
    fig.text(0.01, 0.005, it["tci"], fontsize=5.5, color="0.45")
    pdf.savefig(fig, dpi=150); plt.close(fig)

# ------------------------------------------------------------------ assemble
def lbl(dct): s = [l for l in L if int(dct[l]) == 1]; return s
items = []
for r, split in hold:
    sid = r["scene_id"]; gt = lbl(r); pr = lbl(pred[sid])
    err = " ".join([f"+{l}" for l in pr if l not in gt] + [f"-{l}" for l in gt if l not in pr])
    items.append(dict(row=r, sid=sid, split=split, gt=gt, pred=pr, gt_s=", ".join(gt) or "clean", pr_s=", ".join(pr) or "clean", err=err, tci=pred[sid]["tci_path"]))

if __name__ == "__main__":
    san_tr = sanity(train); san_ho = sanity([r for r, _ in hold])
    n_intro, n_index = 2, int(np.ceil(len(items) / 30))
    for i, it in enumerate(items): it["page"] = n_intro + n_index + i + 1
    total = n_intro + n_index + len(items)
    with PdfPages(OUT) as pdf:
        text_page(pdf, "TCI multilabel v1 - per-image results on val + test (120 images)", [
            ("p", "Each later page shows one TCI (original orientation, 1/4 resolution) with the ground-truth QC labels from dataset_5class_60d_{val,test}.csv, "
                  "the classifier's predicted labels with probabilities and thresholds, and bounding boxes showing where each predicted artifact is seen. "
                  "Images appear in CSV order: 60 val, then 60 test."),
            ("h", "How the boxes are made"),
            ("p", "The classifier (tci_multilabel_v1) makes image-level decisions only; it has no localisation output. Boxes are produced afterwards by a separate, "
                  "rule-based region analysis (scripts/localize.py) that measures each artifact's signature in the sensor frame (image rotated so rows are along-track), "
                  "then maps the regions back to the original image (boxes are therefore tilted with the footprint). Boxes are drawn only for labels the classifier predicts."),
            ("p", "STR striping: 512x512 px tiles where high-pass column (or row) profiles repeat between four sub-blocks of the tile - fixed-pattern stripes repeat, scene texture does not.   "
                  "FPA fpa_norm: chroma step across an NCCM seam, relative to the same step measured at control positions inside the NCCMs; boxed along the seam where the step is high.   "
                  "FLAT flattening: NCCMs whose across-track brightness slope is consistent along-track; boxed over the windows that carry the trend.   "
                  "BAND act_color_banding: along-track colour bands (band-passed R and B chroma) that persist across the NCCM width; boxed per along-track window.   "
                  "ISO isofit_color: a scene-wide effect, so the full footprint is boxed; inner boxes mark tiles with the most raised red floor (washed / synthetic look)."),
            ("p", "Baselines: a region is 'above baseline' if its score exceeds the 99th percentile of the same score over the 60 clean TRAIN images (no val/test data used). "
                  "Solid box = above baseline. Dashed box = the classifier predicted the label but no region exceeded the baseline; the strongest region is shown and should be treated as a guess."),
            ("h", "Caveats"),
            ("p", "There is no region-level ground truth, so box placement has not been measured for accuracy, only sanity-checked (next page). The region scores are much weaker "
                  "image-level detectors than the classifier, so a box shows where the artifact's signature is strongest in this image, not proof that the artifact is there. "
                  "Scene content (field edges aligned with the sensor axes, coastlines, cloud edges) can create striping, flattening or seam-step responses."),
        ])
        hdr = ["label", "region-score AUC (train, 180)", "pos > baseline (train)", "neg > baseline (train)", "region-score AUC (val+test)", "pos > baseline (v+t)", "neg > baseline (v+t)", "classifier AUC (v+t)"]
        clsauc = {}
        for lab in L:
            y = np.array([int(r[lab]) for r, _ in hold]); p = np.array([float(pred[r["scene_id"]][f"p_{lab}"]) for r, _ in hold]); clsauc[lab] = roc_auc_score(y, p)
        rows = [[lab, f"{san_tr[lab][0]:.2f}", f"{san_tr[lab][2]}/{san_tr[lab][1]}", f"{san_tr[lab][3]}/{san_tr[lab][4]}",
                 f"{san_ho[lab][0]:.2f}", f"{san_ho[lab][2]}/{san_ho[lab][1]}", f"{san_ho[lab][3]}/{san_ho[lab][4]}", f"{clsauc[lab]:.2f}"] for lab in L]
        text_page(pdf, "Region-score sanity check", [
            ("p", "If a region score responds to its artifact, its maximum over the image should be higher on images labelled with that artifact. "
                  "The table gives that image-level AUC, and how many labelled (pos) and unlabelled (neg) images have at least one region above the clean baseline. "
                  "The classifier's AUC is shown for comparison. Train numbers include the 60 clean images that set the baselines, so their neg counts are optimistic."),
            ("table", (hdr, rows, [0.13, 0.135, 0.11, 0.11, 0.135, 0.1, 0.1, 0.1])),
            ("p", "Read: a region-score AUC well above 0.5 means boxes for that label tend to sit on a real signature. Near 0.5 means the boxes for that label are unreliable; "
                  "use them as a pointer of where to look, not as a detection."),
            ("h", "Baselines (99th percentile on clean train images)"),
            ("p", "   ".join(f"{k}: {v:.4g}" for k, v in TH.items())),
        ])
        index_pages(pdf, items)
        for i, it in enumerate(items):
            it["d"] = ld(it["sid"]); image_page(pdf, it, total); it.pop("d")
    json.dump(dict(thresholds=TH, sanity_train=san_tr, sanity_holdout=san_ho), open(f"{W}/report_val_test/per_image_report_meta.json", "w"), indent=1, default=float)
    print("wrote", OUT, total, "pages")
