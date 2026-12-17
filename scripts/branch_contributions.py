"""Hand-crafted vs DINOv2 contribution to each TRUE-POSITIVE prediction on val+test.

For blended labels the model outputs p = (p_H + p_E) / 2, so the hand-crafted branch contributes p_H/2 and the
embedding branch p_E/2; share_H = p_H / (p_H + p_E). fpa_norm uses the hand-crafted branch only (share_H = 1).
Also reports, per TP, whether each branch alone would have crossed the label threshold.

Features + embeddings for the 120 val/test images are cached in features/holdout_*; the recombined p is checked
against reports/predictions_val_test.csv.
Run inside the phsicor_random container.
"""
import os, sys, csv, json, warnings, numpy as np, pandas as pd, joblib
warnings.filterwarnings("ignore")
W = "/data/shared/autoqc/claude_multilabel"; D = f"{W}/data"; sys.path.insert(0, f"{W}/scripts")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

L = ["striping", "fpa_norm", "flattening", "act_color_banding", "isofit_color"]
B = joblib.load(f"{W}/models/tci_multilabel_v1.joblib")
FH, FE = f"{W}/features/holdout_handcrafted.csv", f"{W}/features/holdout_dinov2s.npz"
rows = [(r, s) for s in ("val", "test") for r in csv.DictReader(open(f"{D}/dataset_5class_60d_{s}.csv"))]
sids = [r["scene_id"] for r, _ in rows]

# ---------------------------------------------------------------- features + embeddings (cached)
if not (os.path.exists(FH) and os.path.exists(FE)):
    from predict import work
    from embed import Embedder
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(f"{W}/tci_holdout/{s}.jpeg", s) for s in sids]
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(work, jobs))
    pd.DataFrame([f for _, f, _ in res], index=[k for k, _, _ in res]).rename_axis("scene_id").to_csv(FH)
    emb = Embedder(); np.savez_compressed(FE, keys=np.array([k for k, _, _ in res]), E=np.stack([emb(*v) for _, _, v in res]))
    print("cached features + embeddings", flush=True)
H = pd.read_csv(FH, index_col=0).reindex(sids)[B["h_columns"]]
z = np.load(FE); E = pd.DataFrame(z["E"], index=z["keys"]).reindex(sids)
# identical preprocessing to predict.predict_jobs
for c in ["fpa_chroma_ratio", "fpa_gray_ratio"]: H[c] = H[c].fillna(1.0)
for c in ["fpa_seam_chroma_max", "fpa_seam_gray_max", "fpa_seam_consist_max", "nccm_chroma_spread"]: H[c] = H[c].fillna(0.0)
for c in B["log_columns"]: H[c] = np.log1p(H[c])

pred = {r["scene_id"]: r for r in csv.DictReader(open(f"{W}/reports/predictions_val_test.csv"))}
out, maxdiff = [], 0.0
for l in L:
    M = B["models"][l]; pH = M["H"].predict_proba(H)[:, 1]
    pE = M["E"].predict_proba(E)[:, 1] if M["kind"] == "blend" else np.full(len(sids), np.nan)
    p = (pH + pE) / 2 if M["kind"] == "blend" else pH
    for i, (r, s) in enumerate(rows):
        sid = r["scene_id"]; d_ = abs(round(p[i], 4) - float(pred[sid][f"p_{l}"])); maxdiff = max(maxdiff, d_ if np.isfinite(d_) else np.inf)
        out.append(dict(scene_id=sid, split=s, label=l, kind=M["kind"], threshold=M["threshold"], p_H=pH[i], p_E=pE[i], p=p[i],
                        pred=int(p[i] >= M["threshold"]), gt=int(r[l])))
A = pd.DataFrame(out)
print(f"max |recomputed p - saved p| = {maxdiff:.5f}", flush=True)
assert maxdiff < 2e-4, "recomputed probabilities do not match saved predictions"
A["share_H"] = np.where(A.kind == "blend", A.p_H / (A.p_H + A.p_E), 1.0)
A["H_alone"] = A.p_H >= A.threshold; A["E_alone"] = A.p_E >= A.threshold
TP = A[(A["pred"] == 1) & (A["gt"] == 1)].copy()
TP.to_csv(f"{W}/reports/tp_branch_contributions.csv", index=False)
A.to_csv(f"{W}/reports/val_test_branch_probabilities.csv", index=False)

# ---------------------------------------------------------------- summary per label
S = []
for l in L:
    t = TP[TP.label == l]; blend = B["models"][l]["kind"] == "blend"
    if blend:
        both = int((t.H_alone & t.E_alone).sum()); onlyH = int((t.H_alone & ~t.E_alone).sum())
        onlyE = int((~t.H_alone & t.E_alone).sum()); neither = int((~t.H_alone & ~t.E_alone).sum())
    else: both = onlyE = neither = 0; onlyH = len(t)
    S.append(dict(label=l, model="H + E averaged" if blend else "H only", n_tp=len(t), threshold=B["models"][l]["threshold"],
                  mean_p=t.p.mean(), mean_pH=t.p_H.mean(), mean_pE=t.p_E.mean() if blend else np.nan,
                  share_H=t.share_H.mean(), share_H_min=t.share_H.min(), share_H_max=t.share_H.max(),
                  both=both, only_H=onlyH, only_E=onlyE, neither=neither))
S = pd.DataFrame(S); S.to_csv(f"{W}/reports/tp_branch_contribution_summary.csv", index=False)
allb = TP[TP.kind == "blend"]
print(S.round(3).to_string(), flush=True)

# ---------------------------------------------------------------- PDF (3 pages)
OUT = f"{W}/report_val_test/TCI_multilabel_v1_branch_contributions.pdf"
CH, CE = "#0072B2", "#E69F00"
with PdfPages(OUT) as pdf:
    # page 1: method + summary table + stacked bars
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.955, "Hand-crafted vs DINOv2 contribution to true-positive predictions", fontsize=14, weight="bold")
    fig.text(0.07, 0.935, f"tci_multilabel_v1, val + test (120 images), {len(TP)} true-positive labels", fontsize=9.5, color="0.35")
    txt = ("How the probability is formed. For striping, flattening, act_color_banding and isofit_color the model averages two "
           "logistic-regression heads: p = (p_H + p_E) / 2, where p_H uses the 135 hand-crafted features and p_E the DINOv2 "
           "embedding. The hand-crafted branch therefore contributes p_H/2 and the embedding branch p_E/2 to the final probability; "
           "its share is p_H / (p_H + p_E). fpa_norm uses the hand-crafted head only, so its share is 100% by construction. "
           "'Alone' columns ask whether each branch by itself would have crossed the label threshold (would the TP survive "
           "without the other branch?). Probabilities were recomputed from cached features and match the saved predictions "
           f"(max difference {maxdiff:.4f}).")
    import textwrap
    y = 0.905
    for line in textwrap.wrap(txt, 112): fig.text(0.07, y, line, fontsize=8.6); y -= 0.0165
    y -= 0.02
    hdr = ["label", "TPs", "mean p", "mean p_H", "mean p_E", "H share\n(mean, range)", "both\nalone", "only H\nalone", "only E\nalone", "neither\nalone"]
    xs = [0.07, 0.25, 0.31, 0.38, 0.46, 0.54, 0.68, 0.75, 0.82, 0.89]
    for x, h in zip(xs, hdr): fig.text(x, y, h, fontsize=8, weight="bold", va="top")
    y -= 0.04
    for _, s in S.iterrows():
        blend = s.model != "H only"
        vals = [s.label, f"{s.n_tp}", f"{s.mean_p:.2f}", f"{s.mean_pH:.2f}", f"{s.mean_pE:.2f}" if blend else "-",
                f"{100*s.share_H:.0f}% ({100*s.share_H_min:.0f}-{100*s.share_H_max:.0f})" if blend else "100% (H only)",
                f"{s.both}" if blend else "-", f"{s.only_H}", f"{s.only_E}" if blend else "-", f"{s.neither}" if blend else "-"]
        for x, v in zip(xs, vals): fig.text(x, y, v, fontsize=8.4)
        y -= 0.022
    fig.text(0.07, y - 0.005, f"All blended TPs ({len(allb)}): mean hand-crafted share {100*allb.share_H.mean():.0f}%, "
             f"embedding share {100*(1-allb.share_H.mean()):.0f}%.", fontsize=8.6, weight="bold")
    # stacked bars of mean contribution
    ax = fig.add_axes([0.16, 0.345, 0.74, 0.215])
    for i, (_, s) in enumerate(S.iloc[::-1].iterrows()):
        blend = s.model != "H only"
        h = s.mean_pH / 2 if blend else s.mean_pH; e = s.mean_pE / 2 if blend else 0
        ax.barh(i, h, color=CH, height=0.6); ax.barh(i, e, left=h, color=CE, height=0.6)
        ax.plot([s.threshold] * 2, [i - 0.38, i + 0.38], color="black", lw=1.5)
        ax.text(h + e + 0.01, i, f"{100*s.share_H:.0f}% / {100*(1-s.share_H):.0f}%", va="center", fontsize=8)
    ax.set_yticks(range(len(S))); ax.set_yticklabels(S.label[::-1] + "\n(n=" + S.n_tp[::-1].astype(str) + ")", fontsize=8.5)
    ax.set_xlim(0, 1); ax.set_xlabel("mean final probability over TPs, split into branch contributions (black tick = threshold)")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CH), plt.Rectangle((0, 0), 1, 1, color=CE)],
              labels=["hand-crafted (p_H/2)", "DINOv2 embedding (p_E/2)"], loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Mean contribution to the final probability (labels: H share / E share)", fontsize=9.5, loc="left")
    # reading notes (data-driven)
    notes = []
    for _, s in S.iterrows():
        if s.model == "H only": notes.append(f"{s.label}: hand-crafted only by design ({s.n_tp} TPs).")
        elif s.n_tp:
            lead = "hand-crafted" if s.share_H > 0.55 else ("embedding" if s.share_H < 0.45 else "both branches about equally")
            notes.append(f"{s.label}: led by {lead} (H share {100*s.share_H:.0f}%); {s.only_H} TP(s) carried by H alone, "
                         f"{s.only_E} by E alone, {s.both} by either, {s.neither} needed the average of both.")
    y = 0.235
    fig.text(0.07, y, "Reading", fontsize=10, weight="bold"); y -= 0.022
    for n_ in notes:
        for line in textwrap.wrap("- " + n_, 110): fig.text(0.07, y, line, fontsize=8.5); y -= 0.017
    for line in textwrap.wrap("Caveat: shares describe this fixed averaging rule, not causal importance; small labels (isofit 1 TP, "
                              "fpa_norm and flattening 6 each) give unstable averages.", 120):
        y -= 0.016; fig.text(0.07, y, line, fontsize=8, color="0.35")
    pdf.savefig(fig); plt.close(fig)

    # page 2: scatter p_H vs p_E for blended TPs
    fig, axs = plt.subplots(2, 2, figsize=(8.27, 11.69)); axs = axs.ravel()
    fig.suptitle("Branch probabilities for each blended true positive (p_H vs p_E)", fontsize=12, weight="bold", x=0.07, ha="left", y=0.97)
    for ax, l in zip(axs, [l for l in L if B["models"][l]["kind"] == "blend"]):
        t = TP[TP.label == l]; thr = B["models"][l]["threshold"]
        ax.axvline(thr, color="0.6", ls="--", lw=0.8); ax.axhline(thr, color="0.6", ls="--", lw=0.8)
        ax.plot([0, 1], [2 * thr, 2 * thr - 1], color="black", lw=0.8)        # p_H + p_E = 2*thr  (average = threshold)
        ax.scatter(t.p_H, t.p_E, s=28, color="#555", zorder=3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("p_H (hand-crafted)"); ax.set_ylabel("p_E (DINOv2)")
        ax.set_title(f"{l}  (n={len(t)}, H share {100*t.share_H.mean():.0f}%)" if len(t) else l, fontsize=9.5)
        ax.text(0.98, 0.02, "dashed: threshold per branch\nsolid: average = threshold", transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.text(0.07, 0.03, "Points right of the vertical dashed line: hand-crafted alone would have predicted the label. Above the horizontal "
             "line: embedding alone would have. Every TP lies above the solid line (their average crossed the threshold).", fontsize=8, wrap=True)
    pdf.savefig(fig); plt.close(fig)

    # page 3: per-TP table
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.96, f"All {len(TP)} true positives", fontsize=12, weight="bold")
    cols = ["scene", "split", "label", "p_H", "p_E", "p", "thr", "H share"]; xs = [0.07, 0.25, 0.31, 0.53, 0.60, 0.67, 0.74, 0.81]
    T = TP.sort_values(["label", "share_H"]); y = 0.935
    per_col = 68; col_off = 0
    for x, h in zip(xs, cols): fig.text(x, y, h, fontsize=7.5, weight="bold")
    y -= 0.013
    for _, t in T.iterrows():
        vals = [t.scene_id, t.split, t.label, f"{t.p_H:.2f}", "-" if np.isnan(t.p_E) else f"{t.p_E:.2f}", f"{t.p:.2f}", f"{t.threshold:.2f}", f"{100*t.share_H:.0f}%"]
        for x, v in zip(xs, vals): fig.text(x, y, v, fontsize=7)
        y -= 0.0128
    fig.text(0.07, 0.015, "Full data: reports/tp_branch_contributions.csv (TPs) and reports/val_test_branch_probabilities.csv (all 600 image-label pairs).", fontsize=7, color="0.35")
    pdf.savefig(fig); plt.close(fig)
print("wrote", OUT, flush=True)
