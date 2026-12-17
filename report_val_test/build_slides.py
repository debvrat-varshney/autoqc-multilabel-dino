"""4-slide summary deck (16:9 .pptx, imports into Google Slides) for tci_multilabel_v1.
Run inside phsicor_random:  python build_slides.py
Numbers are read from reports/*.csv so the deck stays in sync with the analysis.
python-pptx is loaded from tools/pylib (project-local install).
"""
import sys, csv, statistics as st
sys.path.insert(0, "/data/shared/autoqc/claude_multilabel/tools/pylib")
import numpy as np, cv2
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION

W = "/data/shared/autoqc/claude_multilabel"; R = f"{W}/report_val_test"
OUT = f"{R}/TCI_multilabel_v1_summary.pptx"
L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
SHORTN = {"striping": "striping", "fpa_norm": "fpa_norm", "flattening": "flattening", "act_color_banding": "colour banding", "isofit_color": "isofit_color"}

# ------------------------------------------------------------------ numbers from the analysis outputs
M = {(r["split"], r["label"]): r for r in csv.DictReader(open(f"{W}/reports/val_test_metrics.csv"))}
IMG = {r["split"]: r for r in csv.DictReader(open(f"{W}/reports/val_test_image_level.csv"))}
BR = {r["label"]: r for r in csv.DictReader(open(f"{W}/reports/tp_branch_contribution_summary.csv"))}
TP = list(csv.DictReader(open(f"{W}/reports/tp_branch_contributions.csv")))
import json
LOC = json.load(open(f"{R}/localization_report_meta.json"))
vt = lambda l, k: float(M[("val+test", l)][k])
blend_tp = [t for t in TP if t["kind"] == "blend"]
share_H_all = st.mean(float(t["share_H"]) for t in blend_tp)
n_imgs = {s: sum(1 for _ in open(f"{W}/data/dataset_5class_60d_{s}.csv")) - 1 for s in ("train", "val", "test")}

# ------------------------------------------------------------------ localisation example figure
def example_figure(sid="FF03_0000022202", out=f"{R}/fig/slide_localization_example.png"):
    sys.argv = ["x"]; sys.path.insert(0, R)
    import build_localization_report as B
    d = B.ld(sid); img = cv2.imread(f"{W}/tci_holdout/{sid}.jpeg", cv2.IMREAD_REDUCED_COLOR_4)
    scale = img.shape[1] / d["orig"][0]
    pr = [l for l in L if B.pred[sid][l] == "1"]
    for l in pr:
        col = tuple(int(B.COL[l][i:i + 2], 16) for i in (5, 3, 1))           # hex -> BGR
        for n_, (rect, strong, note) in enumerate(B.boxes_for(d, l)):
            P = B.to_orig(d, rect, scale).astype(np.int32)
            cv2.polylines(img, [P], True, (0, 0, 0), 14); cv2.polylines(img, [P], True, col, 7)
            tag = f"{B.SHORT[l]}{n_ + 1}"; x, y = P[np.argmin(P.sum(1))]
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 4)
            cv2.rectangle(img, (x, y), (x + tw + 16, y + th + 16), col, -1); cv2.rectangle(img, (x, y), (x + tw + 16, y + th + 16), (0, 0, 0), 3)
            cv2.putText(img, tag, (x + 8, y + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 4, cv2.LINE_AA)
    m = img.max(2) > 8; ys, xs = np.where(m); img = img[ys.min():ys.max(), xs.min():xs.max()]
    f = 1100 / max(img.shape[:2]); img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out, img); return out, img.shape[1] / img.shape[0]

# ------------------------------------------------------------------ deck styling
NAVY, TEAL, AMBER = RGBColor(0x14, 0x2B, 0x38), RGBColor(0x0F, 0x76, 0x7A), RGBColor(0xE0, 0x9A, 0x2B)
INK, MUTED, LIGHT, WHITE, CARD = RGBColor(0x1F, 0x29, 0x33), RGBColor(0x5F, 0x6B, 0x75), RGBColor(0xC9, 0xD6, 0xDD), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xEE, 0xF3, 0xF5)
RED = RGBColor(0xB0, 0x00, 0x20)
HEAD, BODY = "Cambria", "Calibri"
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]

def box(sl, x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, name=None, radius=None):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None: s.fill.background()
    else: s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(1)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE: s.adjustments[0] = radius
    s.shadow.inherit = False
    if name: s.name = name
    return s

def text(sl, x, y, w, h, runs, size=14, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None, bullets=False, space_after=6):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts}) runs."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, side, 0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.space_after = Pt(space_after)
        if bullets:
            pPr = para._p.get_or_add_pPr(); pPr.set("marL", str(Emu(Inches(0.22)))); pPr.set("indent", str(-Emu(Inches(0.22))))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run(); r.text = t; f = r.font
            f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold); f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color); f.name = o.get("font", font)
    if name: tb.name = name
    return tb

def title(sl, t, sub=None, dark=False):
    text(sl, 0.6, 0.45, 12.1, 0.7, t, size=30, bold=True, font=HEAD, color=WHITE if dark else NAVY, name="Title")
    if sub: text(sl, 0.6, 1.17, 12.1, 0.4, sub, size=15, color=LIGHT if dark else MUTED, name="Subtitle")

def notes(sl, t): sl.notes_slide.notes_text_frame.text = t

def style_chart(ch, legend=True, size=12):
    ch.font.size = Pt(size); ch.font.name = BODY; ch.font.color.rgb = INK
    ch.has_legend = legend
    if legend: ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(size)

# ================================================================== slide 1: overview
s = prs.slides.add_slide(BLANK); s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY
title(s, "Automated artifact QC for Phsicor L2A TCIs", "Multilabel classifier v1: what was built, how well it works, what drives it", dark=True)
text(s, 0.6, 2.05, 5.6, 0.4, "The task", size=20, bold=True, font=HEAD, color=AMBER)
text(s, 0.6, 2.6, 5.6, 3.6, [
    [("Flag 5 artifact types ", {"bold": True, "color": WHITE}), ("in TCI.jpeg previews: striping, fpa_norm, flattening, act_color_banding, isofit_color; an image can have several", {"color": LIGHT})],
    [(f"{sum(n_imgs.values())} QC-labelled images ", {"bold": True, "color": WHITE}), (f"({n_imgs['train']} train / {n_imgs['val']} val / {n_imgs['test']} test); labels are noisy and incomplete", {"color": LIGHT})],
    [("Trained on train only; ", {"bold": True, "color": WHITE}), ("val and test were held out until the final evaluation", {"color": LIGHT})],
    [("CPU only, no fine-tuning: ", {"bold": True, "color": WHITE}), ("a frozen DINOv2 backbone plus hand-crafted features, with a small trained linear head", {"color": LIGHT})],
], size=15, bullets=True, space_after=10, color=LIGHT)
I = IMG["val+test"]
stats = [(f"{float(I['macro_auc']):.2f}", "macro AUC on val + test", f"cross-validation on train: {st.mean(float(M[('val+test', l)]['cv_auc']) for l in L):.2f}"),
         (f"{vt('striping', 'auc'):.2f}", "striping AUC (best)", f"precision {vt('striping', 'precision'):.2f}, recall {vt('striping', 'recall'):.2f}"),
         (f"{100 * float(I['any_recall']):.0f}%", "artifact images caught", "flagged with at least one label"),
         (f"{100 * float(I['clean_flagged']):.0f}%", "clean images flagged", f"{round(float(I['clean_flagged']) * int(I['n_clean']))} of {I['n_clean']} false alarms")]
for i, (big, lab, sm) in enumerate(stats):
    x, y = 6.85 + (i % 2) * 3.05, 2.05 + (i // 2) * 2.3
    box(s, x, y, 2.85, 2.05, fill=RGBColor(0x1E, 0x3B, 0x4C), shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=f"Stat card {i + 1}")
    text(s, x + 0.25, y + 0.2, 2.4, 0.85, big, size=44, bold=True, font=HEAD, color=AMBER)
    text(s, x + 0.25, y + 1.07, 2.4, 0.35, lab, size=14, bold=True, color=WHITE)
    text(s, x + 0.25, y + 1.45, 2.4, 0.5, sm, size=11, color=LIGHT)
text(s, 0.6, 6.85, 12.1, 0.3, f"tci_multilabel_v1 · {n_imgs['val'] + n_imgs['test']} held-out images (val + test) · per-image results and localisation in the accompanying PDFs", size=11, color=LIGHT)
notes(s, "Goal: flag the five QC artifact types on TCI previews automatically. 300 labelled images, split 180/60/60; "
         "labels are known to be incomplete, so some 'false positives' are real artifacts. Headline: macro AUC 0.80 on the held-out "
         "120 images, matching cross-validation on train (0.81), so the model generalises as expected. It catches 90% of images "
         "with an artifact but also flags 25% of clean images.")

# ================================================================== slide 2: method
s = prs.slides.add_slide(BLANK)
title(s, "Frozen features plus a small trained linear head", "One pass per image: measure once, then five per-label heads score the same numbers")
def node(x, y, w, h, head, body, fill, fg=WHITE, name=None):
    box(s, x, y, w, h, fill=fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=name)
    text(s, x + 0.15, y + 0.12, w - 0.3, 0.35, head, size=14, bold=True, color=fg)
    text(s, x + 0.15, y + 0.5, w - 0.3, h - 0.6, body, size=11.5, color=fg)
def arrow(x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = MUTED; c.line.width = Pt(1.75)
    ln = c.line._get_or_add_ln(); from pptx.oxml.ns import qn
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
node(0.6, 2.75, 1.9, 1.6, "TCI.jpeg", "RGB preview, about 16k x 9.5k px", NAVY, name="Input")
node(2.95, 2.75, 2.1, 1.6, "Sensor frame", "Rotate so rows = along-track; locate the NCCM seams", NAVY, name="Geometry")
node(5.5, 1.85, 3.0, 1.45, "135 hand-crafted features", "Stripe strength and persistence, seam colour steps, across-track gradients, colour bands, colour stats", TEAL, name="Hand-crafted")
node(5.5, 3.8, 3.0, 1.45, "DINOv2 ViT-S/14 (frozen)", "3 views: whole image + 24 full-res tiles + 12 quarter-res tiles; 2304 numbers, PCA to 48", AMBER, fg=INK, name="DINOv2")
node(8.95, 1.85, 1.75, 1.45, "Logistic reg.", "p_H: 136 weights per label", TEAL, name="Head H")
node(8.95, 3.8, 1.75, 1.45, "Logistic reg.", "p_E: 49 weights per label", AMBER, fg=INK, name="Head E")
node(11.1, 2.75, 1.65, 1.6, "Average", "p = (p_H + p_E) / 2; then per-label threshold", NAVY, name="Fusion")
arrow(2.5, 3.55, 2.95, 3.55); arrow(5.05, 3.3, 5.5, 2.6); arrow(5.05, 3.8, 5.5, 4.5)
arrow(8.5, 2.58, 8.95, 2.58); arrow(8.5, 4.53, 8.95, 4.53); arrow(10.7, 2.58, 11.1, 3.3); arrow(10.7, 4.53, 11.1, 3.8)
text(s, 8.95, 5.35, 3.8, 0.3, "fpa_norm: p_H only (DINOv2 at chance)", size=11, color=MUTED)
cards = [("What is trained", "876 weights in total, in five independent logistic regressions (one per label), with strong L2 regularisation and balanced class weights. DINOv2 and the features are not changed."),
         ("How it was chosen", "5 x repeated 5-fold cross-validation on the 180 training images picked the model per label; each threshold maximises F1 on out-of-fold predictions."),
         ("What it costs", "CPU only. About 10-15 s per image (about 3.5 s each in parallel); refitting after new labels takes seconds, so QC corrections are cheap to learn from.")]
for i, (h, b) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 5.85, 3.9, 1.3, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=f"Card {i + 1}")
    text(s, x + 0.2, 5.95, 3.5, 0.3, h, size=14, bold=True, color=NAVY)
    text(s, x + 0.2, 6.3, 3.5, 0.85, b, size=11, color=INK)
notes(s, "Each image is measured once: 135 hand-written measurements tailored to the five artifacts, and a frozen DINOv2 embedding "
         "from three views. For each label, a logistic regression on each branch gives a probability; the two are averaged and "
         "compared with a per-label threshold. This is linear probing on DINOv2 plus a classic hand-crafted-feature classifier. "
         "Only about 880 weights are learned, which is all 180 images can support; no GPU was needed.")

# ================================================================== slide 3: results
s = prs.slides.add_slide(BLANK)
title(s, "Strong on striping and banding, weak on fpa_norm", "Held-out val + test (120 images) against cross-validation on train; AUC: 1.0 = perfect ranking, 0.5 = chance")
cd = CategoryChartData(); cd.categories = [SHORTN[l] for l in L]
cd.add_series("Cross-validation (train)", [round(vt(l, "cv_auc"), 2) for l in L])
cd.add_series("Val + test", [round(vt(l, "auc"), 2) for l in L])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.75), Inches(6.6), Inches(4.4), cd); gf.name = "AUC chart"; ch = gf.chart
style_chart(ch, size=12)
for ser, colr in zip(ch.series, (LIGHT, TEAL)):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = colr
    ser.data_labels.show_value = True; ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ser.data_labels.font.size = Pt(11); ser.data_labels.number_format = "0.00"; ser.data_labels.number_format_is_linked = False
ch.plots[0].gap_width = 60; ch.plots[0].overlap = -10
va = ch.value_axis; va.minimum_scale = 0.4; va.maximum_scale = 1.0; va.major_unit = 0.1; va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE8, 0xEB); va.format.line.fill.background(); va.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.size = Pt(11); ch.category_axis.format.line.color.rgb = LIGHT
# table
rows = [("label", "positives", "precision", "recall")] + [(SHORTN[l], f"{int(vt(l, 'n_pos'))}", f"{vt(l, 'precision'):.2f}", f"{vt(l, 'recall'):.2f}") for l in L]
tb = s.shapes.add_table(len(rows), 4, Inches(7.6), Inches(1.85), Inches(5.15), Inches(2.6)); tb.name = "Precision recall table"; t = tb.table
for j, wd in enumerate((1.85, 1.1, 1.1, 1.1)): t.columns[j].width = Inches(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = t.cell(i, j); c.text = v; c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (CARD if i % 2 else WHITE)
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        f = p.runs[0].font; f.size = Pt(12.5); f.name = BODY; f.bold = i == 0; f.color.rgb = WHITE if i == 0 else INK
        c.margin_left = c.margin_right = Inches(0.08)
text(s, 7.6, 4.6, 5.15, 1.6, [
    [("Why: ", {"bold": True}), ("striping and banding have distinct, measurable signatures and more examples. fpa_norm and flattening look like natural scene changes "
      "(coastlines on seams, haze gradients) and have few, noisy labels.", {})],
    [("isofit_color ", {"bold": True}), (f"ranks well (AUC {vt('isofit_color', 'auc'):.2f}) but its threshold came from 8 training examples, so it found only "
      f"{int(float(M[('val+test', 'isofit_color')]['tp']))} of {int(vt('isofit_color', 'n_pos'))}.", {})]], size=12.5, space_after=8)
text(s, 0.6, 6.35, 12.1, 0.8, [[("Image level: ", {"bold": True, "color": NAVY}),
      (f"exact label set right for {round(float(I['exact_match']) * int(I['n']))} of {I['n']} images; "
       f"fpa_norm over-flags ({int(vt('fpa_norm', 'predicted_pos'))} predicted vs {int(vt('fpa_norm', 'n_pos'))} labelled). "
       f"With 6-16 positives per rare label, AUC confidence intervals are 0.3-0.4 wide.", {})]], size=13)
notes(s, "Macro AUC on the held-out images (0.80) matches cross-validation on train (0.81). Per label the gaps go both ways: striping is higher "
         "on held-out data (test AUC 0.95), fpa_norm lower. "
         "fpa_norm is weakest: its threshold favours recall, so 30 of its 36 flags are false alarms. isofit ranks images well but "
         "its strict threshold misses most cases; re-tuning that threshold is cheap. Treat the rare-label numbers as rough because "
         "there are so few positives.")

# ================================================================== slide 4: explainability + next steps
s = prs.slides.add_slide(BLANK)
title(s, "Where it looks, what drives it, and what comes next", "Separate localisation step, branch contributions for the 64 true positives, and the highest-value improvements")
fig, ar = example_figure()
ih = 3.65; iw = min(ih * ar, 3.9)
if ih * ar > 3.9: ih = 3.9 / ar
pic = s.shapes.add_picture(fig, Inches(0.6), Inches(1.85), Inches(iw), Inches(ih)); pic.name = "Localisation example"
pic._element.nvPicPr.cNvPr.set("descr", "Val image FF03_0000022202 with orange striping boxes over water and a yellow fpa_norm box where the coastline crosses a seam")
la = LOC["auc_valtest"]
text(s, 0.6, 1.85 + ih + 0.12, 3.9, 1.55, [
    [("Boxes per predicted label ", {"bold": True}), ("from rule-based region scores (the classifier itself is image-level). Example: striping boxes on visible stripes; "
      "the fpa_norm box sits where the coast crosses a seam, a false positive.", {})],
    [("Reliable for ", {"bold": True}), (f"striping and banding (region AUC {la['striping']:.2f} / {la['act_color_banding']:.2f}); only indicative for fpa_norm and flattening.", {})]],
    size=11, space_after=5)
# branch contribution stacked bar
cd = CategoryChartData(); labs = [l for l in L]
cd.categories = [f"{SHORTN[l]} ({BR[l]['n_tp']})" for l in labs]
cd.add_series("hand-crafted", [round(100 * float(BR[l]["share_H"])) for l in labs])
cd.add_series("DINOv2", [round(100 * (1 - float(BR[l]["share_H"]))) for l in labs])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, Inches(4.85), Inches(1.75), Inches(4.0), Inches(3.75), cd); gf.name = "Branch contribution chart"; ch = gf.chart
style_chart(ch, size=11)
for ser, colr, fg in zip(ch.series, (TEAL, AMBER), (WHITE, INK)):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = colr
    ser.data_labels.show_value = True; ser.data_labels.position = XL_LABEL_POSITION.CENTER
    ser.data_labels.font.size = Pt(11); ser.data_labels.font.color.rgb = fg; ser.data_labels.number_format = '0"%"'; ser.data_labels.number_format_is_linked = False
ch.plots[0].gap_width = 55; ch.category_axis.reverse_order = True; ch.category_axis.tick_labels.font.size = Pt(11)
ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False; ch.category_axis.format.line.fill.background()
text(s, 4.85, 5.6, 4.0, 1.5, [
    [("Share of the final probability ", {"bold": True}), (f"for true positives (count in brackets). Overall {100 * share_H_all:.0f}% hand-crafted / {100 * (1 - share_H_all):.0f}% DINOv2.", {})],
    [("Banding leans on hand-crafted features, flattening on DINOv2; ", {"bold": True}), ("fpa_norm is hand-crafted by design.", {})]], size=11, space_after=5)
# next steps
box(s, 9.2, 1.85, 3.55, 5.25, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04, name="Next steps card")
text(s, 9.45, 2.0, 3.1, 0.4, "Next steps", size=18, bold=True, font=HEAD, color=NAVY)
steps = [("More labels for rare classes", "30-50+ positives each for the rare labels, plus hard negatives (coastlines on seams, haze)"),
         ("Re-tune thresholds", "isofit_color and fpa_norm, using training cross-validation only"),
         ("QC active learning", "engineers correct suggestions; refit in seconds; check on a frozen benchmark"),
         ("Pilot L2A spectral features", "45-band seam steps and reflectance checks for fpa_norm, isofit, flattening")]
y = 2.5
for i, (h, b) in enumerate(steps):
    c = box(s, 9.45, y + 0.02, 0.36, 0.36, fill=TEAL, shape=MSO_SHAPE.OVAL, name=f"Step {i + 1} marker")
    text(s, 9.45, y + 0.02, 0.36, 0.36, str(i + 1), size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.95, y, 2.65, 0.3, h, size=13, bold=True, color=INK)
    text(s, 9.95, y + 0.33, 2.65, 0.8, b, size=11, color=MUTED)
    y += 1.15
notes(s, "Left: localisation is a separate rule-based step that boxes the strongest evidence for each predicted label. It is trustworthy "
         "for striping and banding and only a pointer for fpa_norm and flattening. Middle: for true positives the two branches contribute "
         "about equally overall; banding is driven by the hand-crafted features, flattening by DINOv2, and averaging never rescued a TP "
         "by itself. Right: the biggest gains come from more and cleaner labels for the rare classes, then cheap threshold re-tuning, "
         "a QC active-learning loop, and a pilot of 45-band L2A features.")

prs.core_properties.title = "TCI multilabel v1 - summary"; prs.core_properties.author = "Debvrat Varshney"
prs.save(OUT); print("wrote", OUT)
