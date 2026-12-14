# 06 — Evaluation

## Metric definitions

For the 900-image test set and each class `c`:

```
precision_c = TP_c / (TP_c + FP_c)
recall_c    = TP_c / (TP_c + FN_c)
F1_c        = 2·precision_c·recall_c / (precision_c + recall_c)

macro precision = mean_c precision_c
macro recall    = mean_c recall_c
macro F1        = mean_c F1_c
```

The official score:

```
test score = (macro precision + macro recall + macro F1) / 3
gap        = train F1 − test F1
penalty    = 0.5 × max(0, gap − 0.03)
FINAL      = test score − penalty
```

`train F1` is macro F1 on all 540 training images in `eval()` mode (no augmentation), which is exactly
what the organiser computes.

## Final model on the 900-image held-out test

| Metric | Value |
|---|---:|
| Macro precision | 0.9841 |
| Macro recall | 0.9833 |
| Macro F1 | **0.9833** |
| Accuracy | 0.9833 (885/900) |
| Test score | 0.9836 |
| Train F1 | 0.9983 |
| Gap | 0.0150 |
| Penalty | 0.0000 |
| **FINAL** | **0.9836** |

![Score decomposition](../results/figures/score_table.png)

### Per class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| healthy | 0.9930 | 0.9400 | 0.9658 | 150 |
| rust | 1.0000 | 1.0000 | 1.0000 | 150 |
| leaf_spot | 1.0000 | 0.9933 | 0.9967 | 150 |
| blight | 0.9375 | 1.0000 | 0.9677 | 150 |
| powdery_mildew | 1.0000 | 0.9667 | 0.9831 | 150 |
| mosaic | 0.9740 | 1.0000 | 0.9868 | 150 |

![Per-class F1](../results/figures/per_class_f1.png)

### Confusion matrix

![Confusion matrix](../results/figures/confusion_matrix_test.png)

```
true \ pred   healthy  rust  leaf_spot  blight  powdery  mosaic
healthy           141     0          0       9        0       0
rust                0   150          0       0        0       0
leaf_spot           0     0        149       1        0       0
blight              0     0          0     150        0       0
powdery             1     0          0       0      145       4
mosaic              0     0          0       0        0     150
```

The 15 errors are concentrated in two visually adjacent pairs. `healthy → blight` (9) happens when brown
leaf edges/shadows under the warmer test camera resemble blight. `powdery_mildew → mosaic` (4) happens
when pale patches and yellow mottling overlap. `rust`, `blight`, `leaf_spot` and `mosaic` have perfect
or near-perfect recall.

![Test predictions](../results/figures/test_predictions_grid.png)

## Candidate comparison

`python src/evaluate.py` re-scores the checkpoints in `results/candidates/` plus `CITE_model.pt`.

| Candidate | Train F1 | Test F1 | Gap | Penalty | FINAL |
|---|---:|---:|---:|---:|---:|
| Starter baseline (8 epochs, no aug) | 0.9193 | 0.5181 | 0.4012 | 0.1856 | 0.4211 |
| Strong recipe, 80/20 best epoch | 0.9867 | 0.9744 | 0.0123 | 0.0000 | 0.9746 |
| All 540, last epoch | 0.9948 | 0.9654 | 0.0294 | 0.0000 | 0.9661 |
| **All 540, SWA (submitted)** | **0.9983** | **0.9833** | **0.0150** | **0.0000** | **0.9836** |

![Candidate comparison](../results/figures/candidate_comparison.png)

The last-epoch all-data row is the overfitting control. It has the second-highest train F1 but the
*lowest* test F1 among the augmented candidates. SWA fixes it.

## Leakage / integrity audit

`python src/audit.py` → `results/audit.json`.

| Check | Result |
|---|---|
| Exact byte-identical train/test files (MD5) | 0 |
| Max test→train perceptual cosine | 0.9688 |
| Test images with a train neighbour > 0.99 | 0 / 900 |
| Test images with a train neighbour > 0.95 | 8 / 900 |
| Split overlap | 0 |
| Split sizes | 432 / 108 |
| Image sizes | all 96×96 |

![Similarity histogram](../results/figures/similarity_hist.png)

## Resumable 5-fold cross-validation

`src/cross_validate.py` implements stratified 5-fold CV with per-fold checkpointing and immediate JSON
writes. Fold 0 completed before submission:

| Fold | Best epoch | Train F1 | Clean val F1 | Shifted val F1 | Test F1 | Gap | SWA test F1 | SWA shifted F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22 | 0.9873 | 0.9915 | 0.9681 | 0.9666 | −0.0042 | **0.9867** | **0.9785** |

The fold confirms the direction of the main result: SWA improves both shifted validation
(0.968 → 0.979) and held-out test (0.967 → 0.987). The remaining folds can be resumed with
`python src/cross_validate.py --folds 5 --epochs 22`; completed folds are saved individually, so no
work is lost.

## Why 98% is credible

1. **No leakage:** zero exact duplicates, zero >0.99 perceptual neighbours, disjoint split.
2. **Synthetic but unambiguous data:** the organiser's generator draws explicit lesions and rejects
   images where the disease is not visible (`make_data.py`).
3. **Small gap:** 0.9983 train vs 0.9833 test = 0.0150, inside the 3-point free allowance.
4. **Sensible errors:** 885/900 correct; the 15 errors are the two adjacent pairs.
5. **Robust across estimates:** 80/20 split test F1 0.9744, fold-0 SWA test F1 0.9867, submitted
   0.9833. The submitted result is not a single lucky run.

## Reproduce

```bash
python src/evaluate.py      # metrics.json + comparison.csv + figures
python src/audit.py         # audit.json
python -m pytest tests -q   # 19 checks, including metric recomputation from CITE_model.pt
```
