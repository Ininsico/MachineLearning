# Scripts

## `make_figures.py`

Generates every figure used by the README, docs and reports:

```bash
python scripts/make_figures.py
```

Outputs to `results/figures/`, plus the required root `learning_curves.png`.

| Figure | Source |
|---|---|
| `class_samples.png` | first 3 train images per class |
| `data_distribution.png` | train CSV counts vs balanced test |
| `augmentation_grid.png` | one image + 8 random `augment()` draws |
| `architecture.png` | `CITENet(6)` module shapes and parameter counts |
| `training_pipeline.png` | exact order of training operations |
| `learning_curves.png` | `results/final_split.json` history |
| `confusion_matrix_test.png` | `results/metrics.json` confusion |
| `per_class_f1.png` | `results/metrics.json` per-class F1 |
| `candidate_comparison.png` | four checkpoints from `results/metrics.json` |
| `score_table.png` | precision/recall/F1/gap/penalty/final |
| `similarity_hist.png` | recomputes 900×540 perceptual cosine similarity |
| `test_predictions_grid.png` | 18 held-out predictions, green/red |
| `gradcam_grid.png` | Grad-CAM on one correct test image per class |

## Notes

* Uses `matplotlib` Agg backend; no display needed.
* Imports `src/citenet.py`, `src/training.py` and `src/paths.py`; run from the repo root.
* The Grad-CAM figure implements the same math as `server/app.py` (global-average-pooled gradients of
  the predicted class at `layer4`).
