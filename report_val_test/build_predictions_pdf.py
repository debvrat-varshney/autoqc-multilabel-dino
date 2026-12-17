"""Pages are rendered at 170 dpi and stored as JPEG (PIL PDF writer) to keep the file small; text is not searchable.
One page per val/test image: TCI, ground-truth QC labels, tci_multilabel_v1 predictions (probability vs threshold).
Reads only: data/dataset_5class_60d_{val,test}.csv, reports/predictions_val_test.csv, the model joblib (thresholds), tci_holdout/*.jpeg.
"""
import csv, textwrap, numpy as np, cv2, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io
from PIL import Image

W = "/data/shared/autoqc/claude_multilabel"; D = "/data/shared/autoqc/claude_multilabel/data"
OUT = f"{W}/report_val_test/TCI_multilabel_v1_val_test_predictions.pdf"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
RED, GREEN, GREY = "#B00020", "#1B7837", "0.45"

pred = {r["scene_id"]: r for r in csv.DictReader(open(f"{W}/reports/predictions_val_test.csv"))}
THR = {l: joblib.load(f"{W}/models/tci_multilabel_v1.joblib")["models"][l]["threshold"] for l in L}
items = []
for split in ("val", "test"):
    for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{split}.csv")):
        sid = r["scene_id"]; p = pred[sid]
        gt = [l for l in L if r[l] == "1"]; pr = [l for l in L if p[l] == "1"]
        err = " ".join([f"+{l}" for l in pr if l not in gt] + [f"-{l}" for l in gt if l not in pr])
        items.append(dict(sid=sid, split=split, gt=gt, pr=pr, err=err, row=r, p=p))

A4L = (11.69, 8.27)
N_INTRO = 1; PER_IDX = 30; N_IDX = int(np.ceil(len(items) / PER_IDX))
for i, it in enumerate(items): it["page"] = N_INTRO + N_IDX + i + 1
TOTAL = N_INTRO + N_IDX + len(items)
fmt = lambda ls: ", ".join(ls) or "clean"

def intro(pdf):
    fig = plt.figure(figsize=A4L)
    fig.text(0.05, 0.92, "TCI multilabel v1 - predictions on val + test (120 images)", fontsize=16, weight="bold")
    y = 0.85
    paras = [
        "Each image page shows one TCI (1/4 resolution, original orientation), its ground-truth QC labels from dataset_5class_60d_{val,test}.csv, "
        "and the labels predicted by models/tci_multilabel_v1.joblib. A label is predicted when its probability reaches that label's threshold "
        "(chosen on training cross-validation; shown as a black tick on each bar). Images appear in CSV order: 60 val, then 60 test.",
        "Outcome per label: TP = predicted and in ground truth; FP = predicted but not in ground truth; FN = in ground truth but not predicted; TN = neither. "
        "Errors are written +label (FP) and -label (FN). The ground-truth labels are known to be incomplete, so some FPs may be real artifacts.",
        "Thresholds: " + "   ".join(f"{l} {THR[l]:.3f}" for l in L),
        "Source CSV of these predictions: claude_multilabel/reports/predictions_val_test.csv (with per-label probabilities). "
        "Ground truth vs prediction per image: claude_multilabel/reports/val_test_per_image.csv.",
    ]
    for ptxt in paras:
        for line in textwrap.wrap(ptxt, 140): fig.text(0.05, y, line, fontsize=10); y -= 0.03
        y -= 0.02
    # per-label counts
    hdr = ["label", "GT positives", "predicted", "TP", "FP", "FN"]; xs = [0.05, 0.25, 0.36, 0.46, 0.53, 0.60]
    for x, h in zip(xs, hdr): fig.text(x, y, h, weight="bold", fontsize=10)
    y -= 0.032
    for l in L:
        g = np.array([l in it["gt"] for it in items]); p = np.array([l in it["pr"] for it in items])
        for x, v in zip(xs, [l, g.sum(), p.sum(), (g & p).sum(), (p & ~g).sum(), (g & ~p).sum()]): fig.text(x, y, str(v), fontsize=10)
        y -= 0.03
    exact = sum(set(it["gt"]) == set(it["pr"]) for it in items)
    fig.text(0.05, y - 0.02, f"Exact label-set match: {exact}/{len(items)} images.", fontsize=10)
    pdf.savefig(fig); plt.close(fig)

def index(pdf):
    for p0 in range(0, len(items), PER_IDX):
        fig = plt.figure(figsize=A4L)
        fig.text(0.05, 0.94, f"Index ({p0 + 1}-{min(p0 + PER_IDX, len(items))} of {len(items)})", fontsize=14, weight="bold")
        xs = [0.05, 0.09, 0.22, 0.27, 0.50, 0.73]; y = 0.89
        for x, h in zip(xs, ["page", "scene", "split", "ground truth", "predicted", "errors (+FP / -FN)"]): fig.text(x, y, h, fontsize=8.5, weight="bold")
        y -= 0.026
        for it in items[p0:p0 + PER_IDX]:
            for x, v in zip(xs, [str(it["page"]), it["sid"], it["split"], fmt(it["gt"]), fmt(it["pr"]), it["err"] or "-"]):
                fig.text(x, y, v, fontsize=7.8, color=RED if (x == xs[-1] and it["err"]) else "black")
            y -= 0.027
        pdf.savefig(fig); plt.close(fig)

def page(pdf, it):
    img = cv2.imread(f"{W}/tci_holdout/{it['sid']}.jpeg", cv2.IMREAD_REDUCED_COLOR_4)[..., ::-1]
    fig = plt.figure(figsize=A4L)
    ax = fig.add_axes([0.01, 0.03, 0.60, 0.90]); ax.imshow(img); ax.set_axis_off()
    fig.text(0.01, 0.955, f"{it['sid']}   ({it['split']})", fontsize=13, weight="bold")
    fig.text(0.99, 0.955, f"page {it['page']} / {TOTAL}", fontsize=8, color=GREY, ha="right")
    x0 = 0.64; y = 0.88
    for k, v, c in (("Ground truth:", fmt(it["gt"]), "black"), ("Predicted:", fmt(it["pr"]), "black"),
                    ("Errors:", it["err"] or "none", RED if it["err"] else GREEN)):
        fig.text(x0, y, k, weight="bold", fontsize=10.5)
        for li, line in enumerate(textwrap.wrap(v, 38)): fig.text(x0 + 0.1, y - 0.03 * li, line, fontsize=10.5, color=c)
        y -= 0.03 * max(1, len(textwrap.wrap(v, 38))) + 0.012
    # table
    y -= 0.03; xs = [x0, x0 + 0.13, x0 + 0.18, x0 + 0.23, x0 + 0.27, x0 + 0.30]
    for x, h in zip(xs, ["label", "p", "thr", "pred", "GT", "outcome"]): fig.text(x, y, h, weight="bold")
    y -= 0.03
    for l in L:
        p = float(it["p"][f"p_{l}"]); pr = int(it["p"][l]); gt = int(it["row"][l])
        oc = {(1, 1): "TP", (1, 0): "FP", (0, 1): "FN", (0, 0): "TN"}[(pr, gt)]
        for x, v in zip(xs, [l, f"{p:.2f}", f"{THR[l]:.2f}", str(pr), str(gt), oc]):
            fig.text(x, y, v, color={"TP": GREEN, "TN": GREY}.get(oc, RED) if x == xs[-1] else "black",
                     weight="bold" if (x == xs[-1] and oc in ("FP", "FN")) else "normal")
        y -= 0.028
    # probability bars
    bx = fig.add_axes([x0 + 0.1, 0.24, 0.24, 0.26])
    ps = [float(it["p"][f"p_{l}"]) for l in L][::-1]; labs = L[::-1]
    cols = [{(1, 1): GREEN, (1, 0): RED, (0, 1): "#F4A6A6", (0, 0): "0.75"}[(int(it["p"][l]), int(it["row"][l]))] for l in labs]
    bx.barh(range(len(L)), ps, color=cols, height=0.6)
    for i, l in enumerate(labs): bx.plot([THR[l]] * 2, [i - 0.38, i + 0.38], color="black", lw=1.6)
    bx.set_yticks(range(len(L))); bx.set_yticklabels(labs, fontsize=8); bx.set_xlim(0, 1); bx.tick_params(axis="x", labelsize=7.5)
    bx.set_xlabel("predicted probability (tick = threshold)", fontsize=8)
    for s in ("top", "right"): bx.spines[s].set_visible(False)
    fig.text(x0 + 0.02, 0.15, "bar colour:  green TP   red FP   pink FN   grey TN", fontsize=7.5, color=GREY)
    fig.text(0.01, 0.008, it["p"]["tci_path"], fontsize=5.5, color=GREY)
    pdf.savefig(fig); plt.close(fig)

class JpegPages:
    """collects matplotlib figures as JPEG-compressed RGB pages; written as one PDF by PIL."""
    def __init__(self, dpi=170): self.dpi, self.pages = dpi, []
    def savefig(self, fig):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=self.dpi); b.seek(0)
        im = Image.open(b).convert("RGB"); j = io.BytesIO(); im.save(j, "JPEG", quality=85); j.seek(0)
        self.pages.append(Image.open(j))
    def write(self, path): self.pages[0].save(path, "PDF", save_all=True, append_images=self.pages[1:], resolution=self.dpi)

pdf = JpegPages()
intro(pdf); index(pdf)
for it in items: page(pdf, it)
pdf.write(OUT)
print("wrote", OUT, TOTAL, "pages")
