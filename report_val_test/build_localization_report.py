"""Per-image val/test localisation report: TCI with a coloured box per predicted artifact region.

Boxes come from scripts/localize.py region maps (rule-based, separate from the classifier); drawn only for labels the
classifier predicts. Region baselines = 99th percentile of the same region score over the 60 clean TRAIN images
(flattening: 95th, per NCCM). Solid box = region above baseline; dashed = nothing above baseline, strongest region shown.
Pages are rendered to JPEG (PIL PDF writer) to keep the file small.
"""
import csv, pickle, json, io, textwrap, numpy as np, cv2, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score
from PIL import Image

W = "/data/shared/autoqc/claude_multilabel"; D = f"{W}/data"
OUT = f"{W}/report_val_test/TCI_multilabel_v1_val_test_localization.pdf"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
COL = {"striping": "#D55E00", "fpa_norm": "#F0E442", "flattening": "#56B4E9", "act_color_banding": "#CC79A7", "isofit_color": "#009E73"}
SHORT = {"striping": "STR", "fpa_norm": "FPA", "flattening": "FLAT", "act_color_banding": "BAND", "isofit_color": "ISO"}
RED, GREEN, GREY = "#B00020", "#1B7837", "0.45"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
ld = lambda s: pickle.load(open(f"{W}/localization/{s}.pkl", "rb"))

read = lambda s: list(csv.DictReader(open(f"{D}/dataset_5class_60d_{s}.csv")))
train = read("train"); hold = [(r, "val") for r in read("val")] + [(r, "test") for r in read("test")]
pred = {r["scene_id"]: r for r in csv.DictReader(open(f"{W}/reports/predictions_val_test.csv"))}
THR = {l: joblib.load(f"{W}/models/tci_multilabel_v1.joblib")["models"][l]["threshold"] for l in L}

# ------------------------------------------------------------------ region maps used per label
MAP = {"striping": "striping_tail", "fpa_norm": "fpa_norm", "flattening": "flattening", "act_color_banding": "act_color_banding", "isofit_color": "isofit_red"}
PCT = {"striping": 99, "fpa_norm": 99, "flattening": 95, "act_color_banding": 99, "isofit_color": 99}
SUMMARY = {"striping": lambda v: np.percentile(v, 90), "fpa_norm": lambda v: np.percentile(v, 90), "flattening": np.max,
           "act_color_banding": lambda v: np.percentile(v, 90), "isofit_color": np.median}
WHAT = {"striping": "fraction of isolated strong stripes per 512-px tile",
        "fpa_norm": "seam colour step / in-NCCM control step, per 256-px block",
        "flattening": "range of persistent across-track brightness profile per NCCM",
        "act_color_banding": "along- / across-track colour variation per 1024-px window x NCCM",
        "isofit_color": "red-channel floor (p5) per 512-px tile"}
vals = lambda d, l: np.asarray(d[MAP[l]], float)
clean = [r["scene_id"] for r in train if all(r[l] == "0" for l in L)]
CD = {s: ld(s) for s in clean}
TH = {}
for l in L:
    v = np.concatenate([vals(CD[s], l).ravel() for s in clean]); TH[l] = float(np.percentile(v[np.isfinite(v)], PCT[l]))

def img_score(d, l):
    v = vals(d, l).ravel(); v = v[np.isfinite(v)]; return float(SUMMARY[l](v)) if len(v) else np.nan

def sanity(rows):
    out = {}
    for l in L:
        y = np.array([int(r[l]) for r in rows]); s = np.array([img_score(ld(r["scene_id"]), l) for r in rows]); ok = np.isfinite(s)
        out[l] = roc_auc_score(y[ok], s[ok])
    return out

# ------------------------------------------------------------------ boxes in the rotated-crop full-res frame (x0, y0, x1, y1)
def runs(flags, gap=1, minlen=1):
    out = []
    for i in np.where(flags)[0]:
        if out and i - out[-1][1] <= gap + 1: out[-1][1] = i
        else: out.append([i, i])
    return [(a, b) for a, b in out if b - a + 1 >= minlen]

def tile_boxes(S, thr, t, fmt, top=5):
    if not np.isfinite(S).any(): return []                # no fully valid tile (small / fragmented footprint)
    m = np.nan_to_num(S, nan=-np.inf) > thr
    if not m.any():
        i, j = np.unravel_index(np.nanargmax(S), S.shape)
        return [((j * t, i * t, (j + 1) * t, (i + 1) * t), False, "strongest tile: " + fmt(S[i, j]) + " (below baseline)")]
    lab, n = cc_label(m, structure=np.ones((3, 3)))
    comps = sorted(range(1, n + 1), key=lambda c: -(lab == c).sum() * np.nanmax(S[lab == c]))[:top]
    out = []
    for c in comps:
        ys, xs = np.where(lab == c)
        out.append(((xs.min() * t, ys.min() * t, (xs.max() + 1) * t, (ys.max() + 1) * t), True, f"{len(ys)} tile(s), max " + fmt(np.nanmax(S[lab == c]))))
    return out

def boxes_for(d, l):
    H, Wd = d["shape"]; bf = d["bounds_full"]; sx0, sx1 = d["swath_full"]; thr = TH[l]
    if l == "striping":
        S = d["striping_tail"]; vert = d["striping_vertical"]
        bx = tile_boxes(S, thr, d["tile"], lambda v: f"{100 * v:.2f}% stripe columns (baseline {100 * thr:.2f}%)")
        out = []
        for rect, strong, note in bx:
            j0, i0, j1, i1 = [int(c // d["tile"]) for c in rect]
            orient = "vertical" if vert[i0:i1, j0:j1].mean() >= 0.5 else "horizontal"
            out.append((rect, strong, f"{orient} stripes; {note}"))
        return out
    if l == "fpa_norm":
        F = d["fpa_norm"]; b = d["blk"]; sx = d["seams_full"]
        if not sx or not np.isfinite(F).any(): return []
        out = []
        for k in range(F.shape[1]):
            for a, e in runs(np.nan_to_num(F[:, k]) > thr, gap=2, minlen=2):
                out.append(((sx[k] - 320, a * b, sx[k] + 320, (e + 1) * b), True,
                            f"seam {k + 1}/{len(sx)}: colour step {np.nanmedian(F[a:e + 1, k]):.1f}x control (baseline {thr:.1f}x)"))
        if out: return sorted(out, key=lambda o: -(o[0][3] - o[0][1]))[:4]
        i, k = np.unravel_index(np.nanargmax(F), F.shape)
        ok = np.where(np.isfinite(F[:, k]))[0]; a, e = max(ok.min(), i - 3), min(ok.max(), i + 3)
        return [((sx[k] - 320, a * b, sx[k] + 320, (e + 1) * b), False, f"seam {k + 1}/{len(sx)}: strongest step {F[i, k]:.1f}x control (below baseline {thr:.1f}x)")]
    if l == "flattening":
        F = d["flattening"]; X = d["flattening_x"]
        if not np.isfinite(F).any(): return []
        out = [((X[k][0], 0, X[k][1], H), True, f"NCCM {k + 1}/{len(F)}: across-track brightness range {100 * F[k]:.1f}% (baseline {100 * thr:.1f}%)")
               for k in np.argsort(-np.nan_to_num(F, nan=-1)) if np.isfinite(F[k]) and F[k] > thr and X[k]]
        if out: return out[:3]
        k = int(np.nanargmax(F))
        return [((X[k][0], 0, X[k][1], H), False, f"NCCM {k + 1}/{len(F)}: largest across-track brightness range {100 * F[k]:.1f}% (below baseline {100 * thr:.1f}%)")] if X[k] else []
    if l == "act_color_banding":
        B = d["act_color_banding"]; st, ln = d["band_step"], d["band_len"]
        if not np.isfinite(B).any(): return []
        m = np.nan_to_num(B) > thr; out = []
        for a, e in runs(m.any(1), gap=1):
            ks = np.where(m[a:e + 1].any(0))[0]
            out.append(((bf[ks.min()], a * st, bf[ks.max() + 1], e * st + ln), True,
                        f"colour bands in NCCM {ks.min() + 1}-{ks.max() + 1}, ratio up to {np.nanmax(B[a:e + 1]):.1f} (baseline {thr:.1f})"))
        if out: return sorted(out, key=lambda o: -(o[0][3] - o[0][1]))[:4]
        i, k = np.unravel_index(np.nanargmax(B), B.shape)
        return [((bf[k], i * st, bf[k + 1], i * st + ln), False, f"strongest window, ratio {B[i, k]:.1f} (below baseline {thr:.1f})")]
    if l == "isofit_color":
        R = d["isofit_red"]; t = d["tile"]; ok = np.where(np.isfinite(R))
        if not len(ok[0]): return []
        med = float(np.nanmedian(R)); strong = med > TH["isofit_color_img"]
        out = [((sx0, ok[0].min() * t, sx1, (ok[0].max() + 1) * t), strong,
                f"scene-wide: median red floor {med:.0f} DN (clean-image p90 {TH['isofit_color_img']:.0f})")]
        if (np.nan_to_num(R) > thr).any():
            out += [b for b in tile_boxes(R, thr, t, lambda v: f"red floor {v:.0f} DN (baseline {thr:.0f})", top=3)]
        return out
    return []

TH["isofit_color_img"] = float(np.percentile([np.nanmedian(CD[s]["isofit_red"]) for s in clean], 90))

def to_orig(d, rect, scale):
    x0, y0, x1, y1 = rect; cx, cy = d["crop"]
    pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) + [cx, cy]
    Mi = cv2.invertAffineTransform(np.asarray(d["M"], float))
    return (pts @ Mi[:, :2].T + Mi[:, 2]) * scale

# ------------------------------------------------------------------ pages
A4L = (11.69, 8.27)

class JpegPages:
    def __init__(self, dpi=170): self.dpi, self.pages = dpi, []
    def savefig(self, fig):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=self.dpi); plt.close(fig); b.seek(0)
        im = Image.open(b).convert("RGB"); j = io.BytesIO(); im.save(j, "JPEG", quality=85); j.seek(0); self.pages.append(Image.open(j))
    def write(self, path): self.pages[0].save(path, "PDF", save_all=True, append_images=self.pages[1:], resolution=self.dpi)

def text_page(pdf, title, blocks):
    fig = plt.figure(figsize=A4L); fig.text(0.05, 0.93, title, fontsize=16, weight="bold"); y = 0.87
    for kind, body in blocks:
        if kind == "h": fig.text(0.05, y, body, fontsize=11.5, weight="bold"); y -= 0.035
        elif kind == "p":
            for line in textwrap.wrap(body, 150): fig.text(0.05, y, line, fontsize=9.2); y -= 0.026
            y -= 0.01
        elif kind == "table":
            hdr, rows, widths = body; x = 0.05
            for h, wd in zip(hdr, widths): fig.text(x, y, h, fontsize=8.8, weight="bold"); x += wd
            y -= 0.028
            for r in rows:
                x = 0.05
                for c, wd in zip(r, widths): fig.text(x, y, str(c), fontsize=8.8); x += wd
                y -= 0.026
            y -= 0.015
    pdf.savefig(fig)

def index_pages(pdf, items):
    per = 30
    for p0 in range(0, len(items), per):
        fig = plt.figure(figsize=A4L)
        fig.text(0.05, 0.94, f"Index ({p0 + 1}-{min(p0 + per, len(items))} of {len(items)})", fontsize=14, weight="bold")
        xs = [0.05, 0.09, 0.22, 0.27, 0.50, 0.73]; y = 0.89
        for x, h in zip(xs, ["page", "scene", "split", "ground truth", "predicted (boxed)", "errors (+FP / -FN)"]): fig.text(x, y, h, fontsize=8.5, weight="bold")
        y -= 0.026
        for it in items[p0:p0 + per]:
            for x, v in zip(xs, [str(it["page"]), it["sid"], it["split"], it["gt_s"], it["pr_s"], it["err"] or "-"]):
                fig.text(x, y, v, fontsize=7.8, color=RED if (x == xs[-1] and it["err"]) else "black")
            y -= 0.027
        pdf.savefig(fig)

def image_page(pdf, it, total):
    r, d, sid = it["row"], ld(it["sid"]), it["sid"]
    img = cv2.imread(f"{W}/tci_holdout/{sid}.jpeg", cv2.IMREAD_REDUCED_COLOR_4)[..., ::-1]
    scale = img.shape[1] / d["orig"][0]
    fig = plt.figure(figsize=A4L)
    ax = fig.add_axes([0.01, 0.03, 0.60, 0.90]); ax.imshow(img); ax.set_axis_off()
    fig.text(0.01, 0.955, f"{sid}   ({it['split']})", fontsize=13, weight="bold")
    fig.text(0.99, 0.955, f"page {it['page']} / {total}", fontsize=8, color=GREY, ha="right")
    stroke = [pe.Stroke(linewidth=3.8, foreground="black"), pe.Normal()]
    notes = []
    for l in L:
        if l not in it["pred"]: continue
        for n_, (rect, strong, note) in enumerate(boxes_for(d, l)):
            P = to_orig(d, rect, scale)
            poly = Polygon(P, closed=True, fill=False, edgecolor=COL[l], lw=2.2, ls="-" if strong else (0, (4, 3)))
            poly.set_path_effects(stroke); ax.add_patch(poly)
            tag = f"{SHORT[l]}{n_ + 1}"
            corner = {"flattening": np.argmax(P[:, 1] - P[:, 0]), "isofit_color": np.argmax(P[:, 0] + P[:, 1])}.get(l, np.argmin(P[:, 0] + P[:, 1]))
            tx, ty = P[corner]
            if l in ("flattening", "isofit_color"): ty -= 0.03 * img.shape[0]          # tags of footprint-sized boxes sit inside the lower corners
            ax.text(tx + 4 if l != "isofit_color" else tx - 60, ty + 4, tag, fontsize=7.5, weight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", fc=COL[l], ec="black", lw=0.6))
            notes.append((tag, strong, note))
    ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
    x0 = 0.64; y = 0.90
    for k, v, c in (("Ground truth:", it["gt_s"], "black"), ("Predicted:", it["pr_s"], "black"), ("Errors:", it["err"] or "none", RED if it["err"] else GREEN)):
        fig.text(x0, y, k, weight="bold", fontsize=10)
        wl = textwrap.wrap(v, 40)
        for li, line in enumerate(wl): fig.text(x0 + 0.095, y - 0.026 * li, line, fontsize=10, color=c)
        y -= 0.026 * max(1, len(wl)) + 0.01
    y -= 0.02; xs = [x0, x0 + 0.13, x0 + 0.18, x0 + 0.23, x0 + 0.27, x0 + 0.30]
    for x, h in zip(xs, ["label", "p", "thr", "pred", "GT", "outcome"]): fig.text(x, y, h, weight="bold", fontsize=8.8)
    y -= 0.026
    for l in L:
        p = float(pred[sid][f"p_{l}"]); pr = int(pred[sid][l]); gt = int(r[l])
        oc = {(1, 1): "TP", (1, 0): "FP", (0, 1): "FN", (0, 0): "TN"}[(pr, gt)]
        fig.patches.append(matplotlib.patches.Rectangle((x0 - 0.013, y - 0.002), 0.009, 0.014, transform=fig.transFigure, fc=COL[l], ec="black", lw=0.4))
        for x, v in zip(xs, [l, f"{p:.2f}", f"{THR[l]:.2f}", str(pr), str(gt), oc]):
            fig.text(x, y, v, fontsize=8.8, color=({"TP": GREEN, "TN": GREY}.get(oc, RED) if x == xs[-1] else "black"),
                     weight="bold" if (x == xs[-1] and oc in ("FP", "FN")) else "normal")
        y -= 0.025
    y -= 0.02; fig.text(x0, y, "Boxes (predicted labels only)", weight="bold", fontsize=9.5); y -= 0.026
    if not notes: fig.text(x0, y, "No artifact predicted - no boxes.", fontsize=8.5); y -= 0.024
    for tag, strong, note in notes:
        for li, line in enumerate(textwrap.wrap(f"{tag}{'' if strong else ' (dashed, weak)'}: {note}", 64)):
            fig.text(x0 + (0 if li == 0 else 0.025), y, line, fontsize=7.6); y -= 0.0205
        if y < 0.16: fig.text(x0, y, "...", fontsize=8); break
    fns = [l for l in L if int(r[l]) == 1 and l not in it["pred"]]
    if fns and y > 0.15:
        for line in textwrap.wrap("Missed by the classifier (no box): " + ", ".join(fns), 64): y -= 0.004; fig.text(x0, y, line, fontsize=7.6, color=RED); y -= 0.02
    hand = [Line2D([], [], color=COL[l], lw=2.4, path_effects=stroke, label=f"{SHORT[l]}  {l}") for l in L]
    hand += [Line2D([], [], color="0.3", lw=1.6, label="solid: above clean baseline"), Line2D([], [], color="0.3", lw=1.6, ls=(0, (4, 3)), label="dashed: strongest, below baseline")]
    fig.legend(handles=hand, loc="lower left", bbox_to_anchor=(x0 - 0.012, 0.02), fontsize=7.3, ncol=2, frameon=False)
    fig.text(0.01, 0.008, pred[sid]["tci_path"], fontsize=5.5, color=GREY)
    pdf.savefig(fig)

items = []
for r, split in hold:
    sid = r["scene_id"]; gt = [l for l in L if r[l] == "1"]; pr = [l for l in L if pred[sid][l] == "1"]
    err = " ".join([f"+{l}" for l in pr if l not in gt] + [f"-{l}" for l in gt if l not in pr])
    items.append(dict(row=r, sid=sid, split=split, gt=gt, pred=pr, gt_s=", ".join(gt) or "clean", pr_s=", ".join(pr) or "clean", err=err))

if __name__ == "__main__":
    import sys
    only = sys.argv[1:]                     # optional scene ids -> preview pages only
    st, sh = sanity(train), sanity([r for r, _ in hold])
    clsauc = {l: roc_auc_score([int(r[l]) for r, _ in hold], [float(pred[r["scene_id"]][f"p_{l}"]) for r, _ in hold]) for l in L}
    n_idx = int(np.ceil(len(items) / 30)); total = 2 + n_idx + len(items)
    for i, it in enumerate(items): it["page"] = 2 + n_idx + i + 1
    pdf = JpegPages()
    if not only:
        text_page(pdf, "TCI multilabel v1 - where the predicted artifacts are (val + test, 120 images)", [
            ("p", "Each image page shows the TCI (original orientation, 1/4 resolution) with the ground-truth QC labels, the classifier's predicted labels "
                  "and probabilities, and one or more coloured boxes for every PREDICTED label, marking where that artifact's signature is strongest. "
                  "Different artifacts have different colours (legend on every page); if an image has two predicted issues, both sets of boxes are drawn. "
                  "Labels the classifier missed (FN) get no box."),
            ("h", "How the boxes are found"),
            ("p", "The classifier only makes image-level decisions, so localisation is a separate rule-based step (scripts/localize.py). The image is rotated to the "
                  "sensor frame (rows = along-track, NCCM strips side by side), each artifact's signature is measured region by region, and the regions are "
                  "mapped back to the original image (boxes are therefore tilted with the footprint)."),
            ("table", (["box", "region score", "region size"], [
                ["STR striping", WHAT["striping"], "512 x 512 px tiles"],
                ["FPA fpa_norm", WHAT["fpa_norm"], "640 px wide strip on the seam, 256-px blocks along it"],
                ["FLAT flattening", WHAT["flattening"], "across-track span of the deviation, full length"],
                ["BAND act_color_banding", WHAT["act_color_banding"], "1024-px along-track windows, NCCM width"],
                ["ISO isofit_color", WHAT["isofit_color"], "whole footprint (scene-wide) + strongest tiles"]], [0.17, 0.48, 0.3])),
            ("p", "Baseline: a region is boxed with a SOLID line if its score exceeds the 99th percentile of the same score over the 60 clean TRAIN images "
                  "(flattening: 95th percentile per NCCM; isofit footprint box: 90th percentile of the clean images' median red floor). No val/test data was used "
                  "to set them. If the classifier predicted a label but no region exceeds its baseline, the strongest region is drawn DASHED - treat it as a guess."),
        ])
        text_page(pdf, "How far to trust the boxes", [
            ("p", "There is no region-level ground truth, so box positions cannot be scored directly. As a sanity check, each region score was summarised per image "
                  "and compared with the image labels: an AUC well above 0.5 means the region score responds to that artifact, so its boxes tend to sit on real "
                  "evidence. The classifier's own AUC is shown for comparison."),
            ("table", (["label", "region score (image summary)", "AUC train (180)", "AUC val+test (120)", "classifier AUC (val+test)", "box reliability"],
                       [[l, {"striping": "p90 of tiles", "fpa_norm": "p90 of seam blocks", "flattening": "max over NCCMs", "act_color_banding": "p90 of windows",
                             "isofit_color": "median of tiles"}[l], f"{st[l]:.2f}", f"{sh[l]:.2f}", f"{clsauc[l]:.2f}",
                         "good" if min(st[l], sh[l]) >= 0.75 else ("moderate" if min(st[l], sh[l]) >= 0.65 else "weak - indicative only")] for l in L],
                       [0.15, 0.2, 0.11, 0.13, 0.15, 0.2])),
            ("p", "Region scores are weaker detectors than the classifier: the classifier combines 135 features and the DINOv2 embedding, a box uses one measurement. "
                  "Scene content can trigger them - field edges or roads aligned with the sensor axes (striping), coastlines or cloud edges crossing a seam (fpa_norm), "
                  "natural brightness gradients such as haze or land/water transitions (flattening). A box says 'the signature is strongest here', not 'proven artifact'."),
            ("h", "Baselines"),
            ("p", "   ".join(f"{l}: {TH[l]:.4g}" for l in L) + f"   isofit footprint: {TH['isofit_color_img']:.0f} DN"),
        ])
        index_pages(pdf, items)
        sel = items
    else:
        sel = [it for it in items if it["sid"] in only]
    for it in sel: image_page(pdf, it, total)
    if only:
        for i, p in enumerate(pdf.pages): p.save(f"{W}/report_val_test/preview_loc_{i}.jpg")
        print("previews", len(pdf.pages))
    else:
        pdf.write(OUT)
        json.dump(dict(baselines=TH, auc_train=st, auc_valtest=sh, classifier_auc=clsauc), open(f"{W}/report_val_test/localization_report_meta.json", "w"), indent=1)
        print("wrote", OUT, total, "pages", flush=True)
