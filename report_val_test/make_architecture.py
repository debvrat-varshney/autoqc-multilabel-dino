"""Architecture + training diagram of the TCI multilabel artifact classifier v1 (values read from the saved model)."""
import os, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.dirname(HERE)
B = joblib.load(f"{W}/models/tci_multilabel_v1.joblib")
L = B["labels"]; NH = len(B["h_columns"])
thr = {l: B["models"][l]["threshold"] for l in L}
blend = [l for l in L if B["models"][l]["kind"] == "blend"]; honly = [l for l in L if l not in blend]
npca = B["models"][blend[0]]["E"].named_steps["pca"].n_components_
C_H = B["models"][L[0]]["H"][-1].C

DARK, MED, LIGHT = (28/255, 17/255, 68/255), (41/255, 19/255, 114/255), (80/255, 45/255, 238/255)
TXT, TXT2 = "#191919", "#555555"
FA, FB, FF, FT, FG = "#e3eefc", "#fde9dd", "#ece8fd", "#eeeeee", "#f6f6f6"     # fills: hand-crafted, embedding, fusion, training, neutral
EA, EB = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TXT})

fig = plt.figure(figsize=(13, 9.6), dpi=170); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 130); ax.set_ylim(0, 96); ax.axis("off")

def box(x, y, w, h, title, body="", fc=FG, ec="#999999", tsize=9.5, bsize=7.8, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    ax.text(x + 1.0, y + h - 1.3, title, size=tsize, weight="bold", va="top", color=DARK)
    if body: ax.text(x + 1.0, y + h - 4.0, body, size=bsize, va="top", color=TXT, linespacing=1.45)

def arrow(x0, y0, x1, y1, color="#666666", text=None, ts=7.3, off=(0, 1.0)):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color, shrinkA=0, shrinkB=0))
    if text: ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, size=ts, ha="center", color=TXT2)

ax.text(2, 94, "TCI multilabel artifact classifier v1: architecture", size=15, weight="bold", color=DARK)
ax.text(2, 90.6, "Two frozen feature extractors, five independent per-label logistic-regression heads, late fusion, per-label thresholds. "
        "Only the heads are trained.", size=9, color=TXT2)

# ---- input + preprocessing
box(2, 74, 17, 13, "Input", "L2A TCI JPEG\nRGB, 8-bit\n~10k × 16k px\n4 NCCMs side by side")
box(23, 74, 52, 13, "Shared preprocessing (no learning)",
    "1. Footprint mask (max RGB > 8) at 1/8 resolution\n"
    "2. Along-track angle from footprint-edge Hough lines (mod 90°)\n"
    "3. Rotate full-res image → rows = along-track, columns = across-track\n"
    "4. Erode mask 33 px (JPEG halo), crop; NCCM seams from footprint steps")
arrow(19.5, 80.5, 22.7, 80.5)

# ---- branch A: hand-crafted
box(2, 44, 47, 26, f"A. Hand-crafted features ({NH})",
    "Full resolution (sensor frame):\n"
    "  • striping: column/row stripe amplitude & persistence (28)\n"
    "  • stray streaks: tile FFT orientation energy (6)\n"
    "1/8 resolution:\n"
    "  • along-track-invariant profiles P(x), Q(y):\n"
    "     seam steps, trends, bands (24)\n"
    "  • same, on smooth / low-texture pixels (25)\n"
    "  • FPA seam colour steps (9) · flattening trends (7)\n"
    "  • colour / column banding (9) · colour & context (25)\n"
    "  • geometry (2)", fc=FA, ec=EA)
box(53, 47, 25, 17, "Head A (per label)",
    f"median impute\n→ log1p on {len(B['log_columns'])} skewed features\n→ standardise\n→ logistic regression\n   L2, C = {C_H}, class-balanced\n   {NH} weights + bias", fc=FA, ec=EA)
arrow(49.3, 55.5, 52.7, 55.5, EA)
ax.text(79, 55.5, "$p_A$", size=12, va="center", color=EA, weight="bold")

# ---- branch B: DINOv2
box(2, 12.5, 21, 25, "B. Image views",
    "From the rotated TCI:\n\n"
    "• whole scene, 1/8 res,\n  padded to 518 × 518  (×1)\n\n"
    "• full-res tiles\n  224 × 224  (×24)\n\n"
    "• 1/4-res tiles\n  224 × 224  (×12)", fc=FB, ec=EB)
box(27, 12.5, 22, 25, "DINOv2 ViT-S/14",
    "self-supervised, LVD-142M\n~22M parameters\nFROZEN (no fine-tuning)\n\n"
    "per view:\n[CLS] ⊕ mean(patch tokens)\n= 384 + 384 = 768-d\n\n"
    "tiles mean-pooled per scale;\n"
    "concat 3 scales → 2304-d", fc=FB, ec=EB)
arrow(23.3, 25, 26.7, 25, EB)
box(53, 14, 25, 17, "Head B (per label)",
    f"median impute\n→ standardise\n→ PCA ({npca} components)\n→ logistic regression\n   L2, C = {C_H}, class-balanced\n   {npca} weights + bias", fc=FB, ec=EB)
arrow(49.3, 23.5, 52.7, 23.5, EB)
ax.text(79, 22.5, "$p_B$", size=12, va="center", color=EB, weight="bold")

arrow(30, 73.7, 25, 70.3, "#666666")
ax.plot([51, 51, 12], [73.7, 40.6, 40.6], color="#666666", lw=1.2); arrow(12, 40.6, 12, 37.9, "#666666")

# ---- fusion + output
box(84, 14, 19, 50, "Late fusion",
    "per label ℓ:\n\n" + "\n".join(f"{l}" for l in blend) + "\n\n  $p_\\ell = (p_A + p_B)/2$\n\n\n"
    + "\n".join(honly) + "\n\n  $p_\\ell = p_A$\n\n  (embeddings hurt\n   fpa_norm in CV)", fc=FF, ec=LIGHT, lw=1.4)
arrow(82, 55.5, 83.7, 55.5, EA); arrow(82, 22.5, 83.7, 22.5, EB)
box(107, 14, 21, 50, "Output (multilabel)",
    "label ℓ = 1 if $p_\\ell \\geq t_\\ell$\n\n" + "\n".join(f"{l}\n   $t$ = {thr[l]:.3f}\n" for l in L)
    + "\nan image can get\nany subset of labels;\nnone = clean", fc=FF, ec=LIGHT, lw=1.4)
arrow(103.3, 39, 106.7, 39, LIGHT)

# ---- training mechanism
ax.text(2, 4.6 + 0.2, "", size=1)
y0 = 0.6; h = 6.2
ax.add_patch(FancyBboxPatch((1, y0 - 0.4), 128, h + 0.8 + 3.2, boxstyle="round,pad=0.2,rounding_size=1", fc="white", ec="#bbbbbb", lw=0.8, ls="--"))
ax.text(2, y0 + h + 1.5, "Training (180 train images only; val/test never used)", size=10, weight="bold", color=DARK)
steps = [("Extract once", f"{NH} features +\n2304-d embedding"),
         ("Binary relevance", "5 independent\nyes/no problems"),
         ("Model selection", "5× repeated stratified\n5-fold CV, 9 candidates"),
         ("Thresholds", "max-F1 on out-of-\nfold predictions"),
         ("Final fit", "heads refit on\nall 180 images"),
         ("Freeze", "tci_multilabel_v1\n.joblib")]
sw = 19.2
for i, (t, b) in enumerate(steps):
    x = 2 + i * (sw + 2.2)
    ax.add_patch(FancyBboxPatch((x, y0), sw, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=FT, ec="#999999", lw=0.8))
    ax.text(x + 0.8, y0 + h - 0.9, t, size=8.2, weight="bold", va="top", color=DARK)
    ax.text(x + 0.8, y0 + h - 3.0, b, size=7.1, va="top", color=TXT, linespacing=1.3)
    if i < len(steps) - 1: arrow(x + sw + 0.1, y0 + h / 2, x + sw + 2.1, y0 + h / 2)

out = f"{HERE}/fig/architecture.png"; fig.savefig(out, dpi=170); print(out)
