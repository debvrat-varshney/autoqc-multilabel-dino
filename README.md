# TCI multilabel artifact classifier (v1)

Trained only on `data/dataset_5class_60d_train.csv` (180 images). Val/test images were downloaded but moved to `tci_holdout/` and never used.

## Pipeline
1. `scripts/geometry.py`: rotate each TCI so the along-track direction is vertical (footprint-edge Hough), find NCCM seams.
2. `scripts/features.py`: ~135 hand-crafted features
   - striping: full-res column/row high-pass profiles in 256-px blocks; amplitude, persistence between blocks, tile-FFT orientation (stray streaks)
   - flattening / FPA norm / column bands: along-track-median across-track profile P(x) (detector-fixed artifacts persist, scene averages out); seam steps, within-NCCM trends
   - act colour banding: along-track chroma bands and their consistency across the swath Q(y)
   - isofit colour: saturation, colourfulness, magenta/green fractions, contrast
   - context: bright/dark/smooth-area fractions (smooth area makes stripes and flattening visible)
3. `scripts/embed.py`: DINOv2-S embeddings (whole scene 518 px + 24 full-res 224 tiles + 12 quarter-res tiles).
4. Per-label logistic regression; `striping/flattening/act_color_banding/isofit_color` = mean of hand-crafted LR and embedding LR (PCA-48); `fpa_norm` = hand-crafted LR only.
   Thresholds = max-F1 on out-of-fold predictions.

## Files
- `models/tci_multilabel_v1.joblib`: final models
- `scripts/predict.py OUT.csv <tci.jpeg | s3 TCI uri | s3 L2A folder> ...`: inference (run inside `phsicor_random`)
- `reports/cv_results.csv`, `reports/final_cv_summary.csv`: 5x repeated 5-fold CV on train
- `reports/oof_predictions_train.csv`, `reports/label_review.csv`, `reports/review_*.png`: out-of-fold disagreements with labels
- `reports/contact/*.png`: training images by class
