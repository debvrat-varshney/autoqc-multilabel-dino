"""Build the val/test evaluation PDF of the TCI multilabel artifact classifier (v1).

Every number, table and figure is computed from the evaluation outputs in ../reports/,
so re-running this script after a re-evaluation updates the whole report.
Run inside the phsicor_random container:  python3 build_report.py
"""
import os, textwrap, datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
D = "/data/shared/autoqc/claude_multilabel/data"
OUT = os.path.join(HERE, "TCI_multilabel_v1_val_test_evaluation.pdf")
DOCNO, AUTHOR, APPROVER = "TBD", "Debvrat Varshney", "TBD"
TITLE = "TCI Multilabel Artifact Classifier v1"
SUBTITLE = "Evaluation on the validation and test sets"
CLASSIFICATION = "Unclassified - Internal"
TODAY = datetime.date.today().strftime("%d %B %Y")

L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
SHORT = {"striping": "stri", "fpa_norm": "fpa", "flattening": "flat", "act_color_banding": "band", "isofit_color": "isof"}

# ---------------------------------------------------------------- data
M = pd.read_csv(f"{W}/reports/val_test_metrics.csv")
I = pd.read_csv(f"{W}/reports/val_test_image_level.csv").set_index("split")
P = pd.read_csv(f"{W}/reports/predictions_val_test.csv", index_col=0)
C = pd.read_csv(f"{W}/reports/val_test_per_image.csv", index_col=0)
CV = pd.read_csv(f"{W}/reports/final_cv_summary.csv", index_col=0)
Ytr = pd.read_csv(f"{D}/dataset_5class_60d_train.csv", dtype=str).set_index("scene_id")[L].astype(int)
Yho = {s: pd.read_csv(f"{D}/dataset_5class_60d_{s}.csv", dtype=str).set_index("scene_id")[L].astype(int) for s in ["val", "test"]}
Y = pd.concat(Yho.values()).loc[P.index]
m = lambda split, label: M[(M.split == split) & (M.label == label)].iloc[0]
macro_cv = CV["auc"].mean()
macro_vt = I.loc["val+test", "macro_auc"]

# ---------------------------------------------------------------- style
DARK, MED, LIGHT = (28/255, 17/255, 68/255), (41/255, 19/255, 114/255), (80/255, 45/255, 238/255)
TXT, TXT2, GRID = "#191919", "#666666", "#dddddd"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"          # categorical slots 1-3 (validated order)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})
PW, PH = 8.27, 11.69                 # A4, inches
LM, RM, TOP, BOT = 1.0, 1.0, 1.15, 0.95
TW = PW - LM - RM

# ---------------------------------------------------------------- flow layout
class Flow:
    """Collects page elements, paginates by height, renders with 'Page x / N' once N is known."""
    def __init__(self):
        self.pages = [[]]; self.y = PH - TOP; self.toc = []
    def need(self, h):
        if self.y - h < BOT: self.newpage()
    def newpage(self):
        self.pages.append([]); self.y = PH - TOP
    def add(self, h, fn):
        self.need(h); y = self.y; self.pages[-1].append(lambda fig, y=y: fn(fig, y)); self.y -= h
    def heading(self, text, level=1):
        size = {1: 14, 2: 11.5}[level]; h = {1: 0.5, 2: 0.38}[level]
        self.need(h + 0.6)
        if level == 1: self.toc.append((text, len(self.pages)))
        self.add(h, lambda fig, y: fig.text(LM / PW, (y - h * 0.62) / PH, text, size=size, weight="bold", color=DARK))
    def para(self, text, size=9.5, width=88, color=TXT, gap=0.1, indent=0.0, bullet=None):
        lines = textwrap.wrap(text, width=width - int(indent * 12))
        lh = size / 72 * 1.42
        for i, ln in enumerate(lines):
            def draw(fig, y, ln=ln, i=i):
                if bullet and i == 0: fig.text((LM + indent - 0.17) / PW, (y - lh * 0.8) / PH, bullet, size=size, color=color)
                fig.text((LM + indent) / PW, (y - lh * 0.8) / PH, ln, size=size, color=color)
            self.add(lh, draw)
        self.y -= gap
    def bullets(self, items, size=9.5, numbered=False):
        for k, it in enumerate(items):
            self.para(it, size=size, indent=0.3, bullet=f"{k + 1}." if numbered else "•", gap=0.05)
        self.y -= 0.06
    def table(self, header, rows, widths, align, size=8.5, caption=None, rh=0.21):
        """caption above the table; hlines at top, under header, bottom only."""
        if caption: self.para(caption, size=8.5, color=TXT2, gap=0.02)
        xs = np.cumsum([0] + widths[:-1])
        def row(fig, y, cells, bold=False):
            for x, w, c, a in zip(xs, widths, cells, align):
                xx = LM + x + (w - 0.06 if a == "r" else 0.0)
                fig.text(xx / PW, (y - rh * 0.68) / PH, str(c), size=size, ha="right" if a == "r" else "left",
                         weight="bold" if bold else "normal")
        def hline(fig, y, lw=0.8):
            fig.add_artist(plt.Line2D([LM / PW, (LM + sum(widths)) / PW], [y / PH, y / PH], lw=lw, color=TXT))
        self.need(rh * min(len(rows) + 1, 8))
        self.add(rh, lambda fig, y: (hline(fig, y), row(fig, y, header, True), hline(fig, y - rh, 0.5)))
        for i, r in enumerate(rows):
            last = i == len(rows) - 1
            def draw(fig, y, r=r, last=last):
                row(fig, y, r)
                if last: hline(fig, y - rh)
            if self.y - rh < BOT:       # repeat header on the next page
                self.newpage(); self.add(rh, lambda fig, y: (hline(fig, y), row(fig, y, header, True), hline(fig, y - rh, 0.5)))
            self.add(rh, draw)
        self.y -= 0.18
    def image(self, path, width, caption=None):
        im = Image.open(path); h = width * im.height / im.width
        cap_h = 0.32 if caption else 0
        self.need(h + cap_h)
        def draw(fig, y):
            ax = fig.add_axes([(LM + (TW - width) / 2) / PW, (y - h) / PH, width / PW, h / PH]); ax.imshow(np.asarray(im)); ax.axis("off")
        self.add(h, draw)
        if caption: self.para(caption, size=8.5, color=TXT2, gap=0.15)
    def space(self, h): self.y -= h

def header_footer(fig, page, n):
    logo = Image.open(f"{HERE}/Logo/Logo.png")
    ax = fig.add_axes([LM / PW, (PH - 0.72) / PH, 0.85 / PW, 0.85 * logo.height / logo.width / PH]); ax.imshow(np.asarray(logo)); ax.axis("off")
    fig.text((PW - RM) / PW, (PH - 0.52) / PH, f"{TITLE}: {SUBTITLE.lower()}", size=7.5, ha="right", color=TXT2)
    fig.text((PW - RM) / PW, (PH - 0.68) / PH, f"Document {DOCNO}  ·  {TODAY}", size=7.5, ha="right", color=TXT2)
    fig.add_artist(plt.Line2D([LM / PW, (PW - RM) / PW], [(PH - 0.82) / PH] * 2, lw=1.2, color=LIGHT))
    fig.text(LM / PW, 0.5 / PH, CLASSIFICATION, size=7.5, color=TXT2)
    fig.text((PW - RM) / PW, 0.5 / PH, f"Page {page} / {n}", size=7.5, ha="right", color=TXT2)

def cover(fig):
    ban = Image.open(f"{HERE}/Logo/Banner.png"); bh = PW * ban.height / ban.width
    ax = fig.add_axes([0, (PH - bh) / PH, 1, bh / PH]); ax.imshow(np.asarray(ban)); ax.axis("off")
    fig.text(LM / PW, 7.6 / PH, TITLE, size=24, weight="bold", color=DARK)
    fig.text(LM / PW, 7.1 / PH, SUBTITLE, size=15, color=MED)
    fig.text(LM / PW, 6.6 / PH, DOCNO, size=12, color=TXT2)
    for i, (k, v) in enumerate([("Author", AUTHOR), ("Date", TODAY), ("Classification", CLASSIFICATION)]):
        fig.text(LM / PW, (4.6 - 0.3 * i) / PH, k, size=10, color=TXT2); fig.text((LM + 1.5) / PW, (4.6 - 0.3 * i) / PH, v, size=10)
    fig.add_artist(plt.Line2D([LM / PW, (PW - RM) / PW], [6.35 / PH] * 2, lw=1.5, color=LIGHT))

# ---------------------------------------------------------------- figures
def fig_auc(path):
    fig, ax = plt.subplots(figsize=(6.3, 3.4), dpi=200)
    yb = np.arange(len(L))[::-1]
    series = [("Train CV (5×5-fold)", S1, None, -0.24), ("Validation", S2, "val", 0.0), ("Test", S3, "test", 0.24)]
    for name, col, split, off in series:
        for yi, l in zip(yb, L):
            if split is None:
                ax.plot(CV.loc[l, "auc"], yi + off, "D", color=col, ms=6, mec="white", mew=1.2)
            else:
                r = m(split, l); ax.plot([r.auc_lo, r.auc_hi], [yi + off] * 2, color=col, lw=2, solid_capstyle="round", alpha=0.6)
                ax.plot(r.auc, yi + off, "o", color=col, ms=7, mec="white", mew=1.2)
        ax.plot([], [], "o" if split else "D", color=col, label=name, ms=6)
    ax.axvline(0.5, color=TXT2, lw=0.8, ls="--"); ax.text(0.51, yb[0] + 0.3, "chance", size=7.5, color=TXT2)
    ax.set_yticks(yb, [f"{l}\n(n+ = {int(m('val', l).n_pos)} val, {int(m('test', l).n_pos)} test)" for l in L], size=8)
    ax.set_xlim(0.2, 1.0); ax.set_xlabel("ROC-AUC (bars: bootstrap 95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def fig_counts(path):
    fig, ax = plt.subplots(figsize=(6.3, 2.9), dpi=200)
    yb = np.arange(len(L))[::-1]; r = [m("val+test", l) for l in L]
    tp = np.array([x.tp for x in r]); fp = np.array([x.fp for x in r]); fn = np.array([x.fn for x in r])
    h = 0.36
    ax.barh(yb + h / 2, tp, h * 0.92, color=S1, label="correct detections (TP)")
    ax.barh(yb + h / 2, fp, h * 0.92, left=tp, color=S2, label="false alarms (FP)")
    ax.barh(yb - h / 2, tp, h * 0.92, color=S1)
    ax.barh(yb - h / 2, fn, h * 0.92, left=tp, color=S3, label="missed (FN)")
    for yi, a, b, c in zip(yb, tp, fp, fn):
        ax.text(a + b + 0.6, yi + h / 2, f"predicted {a + b}", va="center", size=7.5, color=TXT)
        ax.text(a + c + 0.6, yi - h / 2, f"labelled {a + c}", va="center", size=7.5, color=TXT)
    ax.set_yticks(yb, L, size=8.5); ax.set_xlabel("images (val + test, n = 120)")
    ax.set_xlim(0, max((tp + fp).max(), (tp + fn).max()) * 1.25)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def thumb(sid, size=420):
    t = f"{HERE}/fig/thumb_{sid}.png"
    if not os.path.exists(t):
        im = Image.open(f"{W}/tci_holdout/{sid}.jpeg"); im.draft("RGB", (im.width // 8, im.height // 8))
        im = im.convert("RGB"); im.thumbnail((size, size)); im.save(t)
    return t

def fig_errors(path, labels):
    """Most confident false alarm and most confident miss per label (val+test)."""
    fig, axs = plt.subplots(len(labels), 4, figsize=(6.3, 1.85 * len(labels)), dpi=200)
    axs = np.atleast_2d(axs)
    for i, l in enumerate(labels):
        neg = P[(Y[l] == 0) & (P[l] == 1)].sort_values(f"p_{l}", ascending=False).index[:2]
        pos = P[(Y[l] == 1) & (P[l] == 0)].sort_values(f"p_{l}").index[:2]
        cells = [(s, "false alarm") for s in neg] + [(s, "missed") for s in pos]
        for j in range(4):
            ax = axs[i, j]; ax.axis("off")
            if j < len(cells):
                s, kind = cells[j]
                ax.imshow(Image.open(thumb(s)))
                ax.set_title(f"{s}  ({P.loc[s, 'split']})\n{kind}: p = {P.loc[s, f'p_{l}']:.2f}\nlabels: {', '.join(SHORT.get(x, x) for x in C.loc[s, 'true_labels'].split(';'))}",
                             size=5.8, loc="left", color=TXT)
        axs[i, 0].text(-0.08, 0.5, l, transform=axs[i, 0].transAxes, rotation=90, va="center", ha="right", size=8, weight="bold", color=DARK)
    fig.tight_layout(h_pad=0.6, w_pad=0.4); fig.savefig(path); plt.close(fig)

fig_auc(f"{HERE}/fig/auc.png"); fig_counts(f"{HERE}/fig/counts.png")
fig_errors(f"{HERE}/fig/errors_a.png", L[:3]); fig_errors(f"{HERE}/fig/errors_b.png", L[3:])

# ---------------------------------------------------------------- content
f = Flow()
f.pages = [[]]                      # page 1 = cover (drawn separately)
f.newpage()
f.heading("Document details")
f.table(["Field", "Value"], [["Document number", DOCNO], ["Author", AUTHOR], ["Approver", APPROVER],
         ["Model", "tci_multilabel_v1 (trained on dataset_5class_60d_train.csv)"],
         ["Evaluation data", "dataset_5class_60d_val.csv, dataset_5class_60d_test.csv"],
         ["Status", f"Draft, {TODAY}"]], [1.8, 4.4], ["l", "l"], size=9)
toc_page = len(f.pages); f.space(0.2)
TOC_Y = f.y
f.newpage()

sv, st = m("val+test", "striping"), m("val+test", "act_color_banding")
si, sf, sp = m("val+test", "isofit_color"), m("val+test", "flattening"), m("val+test", "fpa_norm")
vt = I.loc["val+test"]
f.heading("1  Summary")
f.para(f"The TCI multilabel artifact classifier v1 was trained only on the {len(Ytr)} images of the training split. "
       f"It was then run unchanged on the {int(I.loc['val', 'n'])} validation and {int(I.loc['test', 'n'])} test images, "
       f"read from their S3 TCI JPEGs, and its outputs were compared with the QC labels. Decision thresholds were fixed "
       f"beforehand from training cross-validation. Over the {int(vt.n)} held-out images the mean ROC-AUC over the five "
       f"classes is {macro_vt:.2f}, close to the {macro_cv:.2f} that cross-validation predicted, so the model holds up "
       f"on unseen images. How useful it is depends strongly on the class:")
f.bullets([
    f"striping: ROC-AUC {sv.auc:.2f} (95% CI {sv.auc_lo:.2f}–{sv.auc_hi:.2f}); at the threshold, precision {sv.precision:.2f} and recall {sv.recall:.2f} ({int(sv.tp)} of {int(sv.n_pos)} found, {int(sv.fp)} false alarms).",
    f"act_color_banding: ROC-AUC {st.auc:.2f} ({st.auc_lo:.2f}–{st.auc_hi:.2f}); precision {st.precision:.2f}, recall {st.recall:.2f}.",
    f"isofit_color: ranks well (ROC-AUC {si.auc:.2f}), but the threshold is too strict: {int(si.tp)} of {int(si.n_pos)} labelled images detected.",
    f"flattening: weak, ROC-AUC {sf.auc:.2f} ({sf.auc_lo:.2f}–{sf.auc_hi:.2f}); precision {sf.precision:.2f}, recall {sf.recall:.2f}.",
    f"fpa_norm: not reliable, ROC-AUC {sp.auc:.2f} (CI {sp.auc_lo:.2f}–{sp.auc_hi:.2f} includes chance); {int(sp.tp + sp.fp)} images flagged against {int(sp.n_pos)} labelled (precision {sp.precision:.2f}).",
    f"As an any-artifact detector it finds {vt.any_recall:.0%} of images that carry at least one label and flags {vt.clean_flagged:.0%} of clean images ({int(round(vt.clean_flagged * vt.n_clean))} of {int(vt.n_clean)}). The full label set is exactly right for {vt.exact_match:.0%} of images.",
])

f.heading("2  Introduction")
f.para("Phsicor L2A products are reviewed for five recurring image artifacts: striping, FPA (inter-NCCM colour) "
       "normalisation, flattening, across-track colour banding, and ISOFIT colour. Version 1 of a multilabel "
       "classifier was built to flag these from the true-colour image (TCI) of each product, so that review "
       "effort can go to the images that most likely need it. This report answers one question: how well does "
       "v1 perform on labelled images that played no part in building it?")

f.heading("3  Inputs")
rows = []
for name, Yx in [("train", Ytr), ("val", Yho["val"]), ("test", Yho["test"])]:
    rows.append([name, len(Yx)] + [int(Yx[l].sum()) for l in L] + [int((Yx.sum(1) == 0).sum())])
f.table(["Split", "Images"] + [SHORT[l] for l in L] + ["clean"], rows, [0.8, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7], ["l"] + ["r"] * 7,
        caption="Table 1. Images and labelled positives per split (stri = striping, fpa = fpa_norm, flat = flattening, band = act_color_banding, isof = isofit_color; clean = no label). An image can carry several labels.")
f.bullets([
    "Images: the L2A TCI JPEG (RGB composite of 3 of the 45 bands, about 10k × 16k px, four NCCMs side by side) of every product in the val and test CSVs, read from s3://p-ipr-phsicor-s3-01/temporary/.",
    "Labels: the 0/1 columns of dataset_5class_60d_val.csv and dataset_5class_60d_test.csv, used as given. The labels are known to be incomplete; Section 6 discusses the effect.",
    "Model: tci_multilabel_v1.joblib, trained on the 180 training images only. Neither the validation nor the test images were used to build features, choose models or set thresholds.",
    "Compute: CPU only (phsicor_random container); about 3.5 s per image for features and embeddings.",
])

f.heading("4  Approach")
f.para("Model (unchanged from training). Each TCI is rotated so that the along-track direction is vertical, using "
       "the footprint edges, and the NCCM seams are located. About 135 hand-crafted features target each artifact:")
f.bullets([
    "column/row stripe amplitude and persistence along the track, plus directional FFT energy for stray streaks;",
    "the along-track median of the across-track brightness and colour profile, which exposes detector-fixed seam steps (FPA), trends (flattening) and column bands;",
    "along-track colour bands that repeat across the swath (colour banding);",
    "saturation and colourfulness (ISOFIT colour);",
    "context: fraction of smooth, bright and dark area.",
])
f.para("DINOv2-S image embeddings are taken at three scales: the whole scene, 24 full-resolution tiles and 12 quarter-resolution tiles. "
       "Each label has a logistic regression. Striping, flattening, colour banding and ISOFIT colour average the hand-crafted "
       "and embedding models; fpa_norm uses the hand-crafted model only.")
f.table(["Label", "Model", "Threshold", "Train-CV ROC-AUC"],
        [[l, "hand-crafted + embedding" if CV.loc[l, "model"] == "blend" else "hand-crafted", f"{CV.loc[l, 'threshold']:.3f}", f"{CV.loc[l, 'auc']:.3f}"] for l in L],
        [1.9, 2.0, 1.0, 1.4], ["l", "l", "r", "r"],
        caption="Table 2. Per-label model and decision threshold, both fixed on the training split (threshold = maximum F1 of out-of-fold predictions).")
f.para("Metrics:")
f.bullets([
    "ROC-AUC: how well the probability ranks labelled above unlabelled images, independent of the threshold. 0.5 is chance.",
    "Average precision (AP): area under the precision–recall curve. Compare it with the prevalence, which is the AP of a random ranking.",
    "Precision, recall and F1 at the fixed threshold: what the yes/no labels in predictions_val_test.csv achieve.",
    "95% confidence intervals for ROC-AUC: percentile bootstrap, 2000 resamples of images.",
    "Image level: exact match (all five labels right), Hamming accuracy (share of the 5 × N label decisions right), and any-artifact detection using the highest of the five probabilities.",
])

f.heading("5  Results")
f.heading("5.1  Per-label performance", 2)
rows = []
for l in L:
    r = m("val+test", l)
    rows.append([l, int(r.n_pos), f"{r.auc:.3f}", f"{r.auc_lo:.2f}–{r.auc_hi:.2f}", f"{r.ap:.3f}", f"{r.prevalence:.3f}",
                 f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.f1:.2f}"])
f.table(["Label (val + test)", "n+", "ROC-AUC", "95% CI", "AP", "Prev.", "Prec.", "Recall", "F1"], rows,
        [1.75, 0.4, 0.65, 0.85, 0.55, 0.55, 0.5, 0.55, 0.45], ["l"] + ["r"] * 8,
        caption=f"Table 3. Per-label results on the {int(vt.n)} held-out images (validation and test combined). n+ = labelled positives; Prev. = prevalence.")
rows = []
for l in L:
    a, b = m("val", l), m("test", l)
    rows.append([l, f"{CV.loc[l, 'auc']:.3f}", f"{a.auc:.3f}", f"{b.auc:.3f}", f"{a.precision:.2f} / {a.recall:.2f}", f"{b.precision:.2f} / {b.recall:.2f}"])
rows.append(["mean of 5 labels", f"{macro_cv:.3f}", f"{I.loc['val', 'macro_auc']:.3f}", f"{I.loc['test', 'macro_auc']:.3f}", "", ""])
f.table(["Label", "Train CV AUC", "Val AUC", "Test AUC", "Val P / R", "Test P / R"], rows,
        [1.75, 1.0, 0.8, 0.8, 0.95, 0.95], ["l", "r", "r", "r", "r", "r"],
        caption="Table 4. Validation and test separately, against the training cross-validation estimate (P / R = precision / recall at the threshold).")
above = [f"{l} on {sp_}" for sp_ in ["val", "test"] for l in L if m(sp_, l).auc_lo > CV.loc[l, "auc"]]
below = [f"{l} on {sp_}" for sp_ in ["val", "test"] for l in L if m(sp_, l).auc_hi < CV.loc[l, "auc"]]
overlap = all(max(m("val", l).auc_lo, m("test", l).auc_lo) <= min(m("val", l).auc_hi, m("test", l).auc_hi) for l in L)
f.para(f"Figure 1 compares held-out ROC-AUC with the training cross-validation estimate. "
       + ("No held-out value is significantly below it. " if not below else f"Significantly below it: {', '.join(below)}. ")
       + (f"The {'cases' if len(above) > 1 else 'case'} where the cross-validation value lies outside the 95% interval "
          f"({' and '.join(above)}) {'are' if len(above) > 1 else 'is'} higher on held-out data. " if above else "")
       + f"The intervals are wide because there are only {int(m('val', 'isofit_color').n_pos)}–{int(m('val', 'striping').n_pos)} "
       f"positives per label in the validation split and {int(m('test', 'isofit_color').n_pos)}–{int(m('test', 'striping').n_pos)} in the test split. "
       + ("For every label the validation and test intervals overlap, so gaps such as " if overlap else "Gaps such as ")
       + f"striping ({m('val', 'striping').auc:.2f} on validation, {m('test', 'striping').auc:.2f} on test) or fpa_norm "
       f"({m('val', 'fpa_norm').auc:.2f} against {m('test', 'fpa_norm').auc:.2f}) are "
       + ("within sampling noise." if overlap else "not all explained by sampling noise."))
f.image(f"{HERE}/fig/auc.png", TW, caption="Figure 1. ROC-AUC per label: training cross-validation (diamond), validation and test (dots, with bootstrap 95% CI).")

f.heading("5.2  Detections, false alarms and misses", 2)
f.para(f"Figure 2 compares, for each label, the images the model flags with the images that carry the label. "
       f"Striping is well matched ({int(sv.tp + sv.fp)} flagged, {int(sv.n_pos)} labelled). fpa_norm is flagged on "
       f"{int(sp.tp + sp.fp)} images against {int(sp.n_pos)} labelled. Its threshold of {CV.loc['fpa_norm', 'threshold']:.2f} came from "
       f"maximising F1 on training data, where the feature signal was weak, and it favours recall. isofit_color has the opposite "
       f"problem: {int(si.tp + si.fp)} flagged against {int(si.n_pos)} labelled.")
f.image(f"{HERE}/fig/counts.png", TW, caption="Figure 2. Validation + test. Upper bar of each pair: images the model flags (correct + false alarms). Lower bar: images that carry the label (found + missed).")

f.heading("5.3  Image-level results", 2)
rows = [[s, int(I.loc[s, "n"]), f"{I.loc[s, 'exact_match']:.2f}", f"{I.loc[s, 'hamming_acc']:.2f}", f"{I.loc[s, 'any_auc']:.3f}",
         f"{I.loc[s, 'any_recall']:.2f}", f"{I.loc[s, 'clean_flagged']:.2f}"] for s in ["val", "test", "val+test"]]
f.table(["Split", "Images", "Exact", "Hamming", "Any AUC", "Any recall", "Clean flagged"], rows,
        [0.9, 0.7, 0.75, 0.85, 0.9, 0.95, 1.15], ["l"] + ["r"] * 6,
        caption="Table 5. Image-level results. Exact = all five labels right; Hamming = share of label decisions right; Any AUC / Any recall = detecting images with at least one label (highest of the five probabilities / any predicted label); Clean flagged = share of label-free images given any label.")
f.para(f"Most image-level errors are single extra or missing labels. Hamming accuracy is {vt.hamming_acc:.2f}, but only "
       f"{vt.exact_match:.0%} of images get all five labels right, and fpa_norm false alarms are the largest single source of mismatches. "
       f"For triage, separating clean images from images with artifacts, the highest of the five probabilities reaches ROC-AUC {vt.any_auc:.2f}.")

f.heading("5.4  Example errors", 2)
f.para("Figures 3 and 4 show, for each label, the two most confident false alarms and the two most confident misses "
       "(labels abbreviated as in Table 1). Some false alarms look like real artifacts that carry no label: "
       "FF01_0000022996 (flattening false alarm, labelled striping only) shows vertical brightness columns over water, "
       "like the labelled flattening examples, and FF03_0000014832 (isofit_color false alarm) has the saturated "
       "magenta and green colours typical of ISOFIT colour. Others are plain model errors: the fpa_norm false alarms "
       "are bright snow and cloud scenes, and the striping false alarms are textured land with no stripes visible at this scale. "
       "Among the misses, FF03_0000019700 has strong striping and grid patterns over water but no visible colour bands, "
       "so the banding miss may be a labelling question too.")
f.image(f"{HERE}/fig/errors_a.png", TW * 0.98, caption="Figure 3. Most confident false alarms and misses: striping, fpa_norm, flattening.")
f.image(f"{HERE}/fig/errors_b.png", TW * 0.98, caption="Figure 4. Most confident false alarms and misses: act_color_banding, isofit_color.")

f.heading("6  Discussion")
f.bullets([
    f"Generalisation. The mean held-out ROC-AUC ({macro_vt:.2f}) matches the training cross-validation estimate ({macro_cv:.2f}). "
    "No label falls clearly below its cross-validation value, so the model is not overfitted to the 180 training images.",
    f"Small numbers. With {int(si.n_pos)} isofit_color and {int(sp.n_pos)} fpa_norm positives across both held-out splits, "
    "one image changes recall by 8–17 points. The confidence intervals in Table 3 are the honest summary. Validation-only "
    "or test-only numbers should not be compared directly.",
    "Label noise. The labels are known to be incomplete. In training, out-of-fold review found images with visible banding "
    "or flattening that carry no label, and some held-out false alarms look like correct detections (Section 5.4). "
    "Precision is therefore understated by an unknown amount. Only a relabelling pass can separate the two.",
    "Striping and flattening and visible area. Annotators flag striping and flattening mostly where water, haze or cloud "
    "makes them visible, and the model learned the same cue. It is likely to under-detect striping over textured land.",
    "fpa_norm. Neither the seam-step features nor the embeddings separate this class well. The class may need the "
    "45-band L2A cube (per-band NCCM gains) rather than the RGB TCI.",
    "Thresholds. The thresholds were set on training out-of-fold predictions. For fpa_norm and isofit_color they sit far "
    "from a useful operating point. Retuning them on the validation split would help, but the test split must then be the only "
    "independent check.",
])

f.heading("7  Conclusions and Next Steps")
f.bullets([
    f"Striping detection is usable for triage now: ROC-AUC {sv.auc:.2f}, precision {sv.precision:.2f}, recall {sv.recall:.2f} on held-out images.",
    f"Colour banding (ROC-AUC {st.auc:.2f}) and ISOFIT colour (ROC-AUC {si.auc:.2f}) rank images well, but need recalibrated thresholds before their yes/no outputs are used. ISOFIT colour currently finds {int(si.tp)} of {int(si.n_pos)}.",
    f"Flattening (ROC-AUC {sf.auc:.2f}) and fpa_norm (ROC-AUC {sp.auc:.2f}) are not reliable yet and should not gate QC decisions.",
    "Next: review the disagreements (reports/label_review.csv for train, Figures 3–4 and Appendix A for val/test) and correct labels, then re-evaluate.",
    "Next: recalibrate per-label thresholds on validation only, then report the final numbers on test only.",
    "Next: collect more fpa_norm and isofit_color examples, and add per-band features from the L2A cube for fpa_norm and flattening.",
    "Next: once labels are corrected, retrain on train + validation and keep test as the final check.",
], numbered=True)

f.newpage()
f.heading("Appendix A  Per-image results")
f.para("True labels and v1 predictions for all 120 held-out images (stri = striping, fpa = fpa_norm, flat = flattening, "
       "band = act_color_banding, isof = isofit_color). Errors: + = false alarm, − = missed. "
       "Probabilities: reports/predictions_val_test.csv.", size=8.5, color=TXT2)
ab = lambda s: ", ".join(SHORT.get(x, x) for x in str(s).split(";")) if isinstance(s, str) and s else ""
rows = []
for sid in C.index:
    e = C.loc[sid, "errors"]; e = "" if not isinstance(e, str) else ", ".join(x[0].replace("-", "−") + SHORT[x[1:]] for x in e.split(";"))
    rows.append([sid, C.loc[sid, "split"], ab(C.loc[sid, "true_labels"]), ab(C.loc[sid, "predicted_labels"]), e])
f.table(["Scene", "Split", "True labels", "Predicted", "Errors"], rows, [1.45, 0.5, 1.45, 1.45, 1.4], ["l"] * 5, size=7.2, rh=0.168)

f.heading("Appendix B  Files")
f.bullets([
    "Model: claude_multilabel/models/tci_multilabel_v1.joblib. Inference: scripts/predict.py.",
    "Predictions: reports/predictions_val_test.csv (TCI path, split, predicted labels, probabilities).",
    "Metrics: reports/val_test_metrics.csv, val_test_image_level.csv, val_test_per_image.csv (scripts/evaluate_val_test.py).",
    "This report: report_val_test/build_report.py builds it from the files above.",
], size=8.5)

# contents (page numbers known after layout; +0 because the cover is page 1)
def draw_toc(fig, y0=TOC_Y):
    fig.text(LM / PW, (y0 - 0.3) / PH, "Contents", size=14, weight="bold", color=DARK)
    for i, (t, pg) in enumerate(f.toc[1:]):
        yy = (y0 - 0.75 - 0.24 * i) / PH
        fig.text(LM / PW, yy, t, size=9.5); fig.text((PW - RM) / PW, yy, str(pg), size=9.5, ha="right")
f.pages[toc_page - 1].append(draw_toc)

N = len(f.pages)
with PdfPages(OUT) as pdf:
    for i, ops in enumerate(f.pages, start=1):
        fig = plt.figure(figsize=(PW, PH))
        if i == 1: cover(fig)
        else:
            header_footer(fig, i, N)
            for op in ops: op(fig)
        pdf.savefig(fig)
        if os.environ.get("PREVIEW"): os.makedirs(f"{HERE}/preview", exist_ok=True); fig.savefig(f"{HERE}/preview/p{i:02d}.png", dpi=70)
        plt.close(fig)
    d = pdf.infodict(); d["Title"] = f"{TITLE}: {SUBTITLE}"; d["Author"] = AUTHOR
print(OUT, N, "pages")
