# Notebooks

The deliverable notebook is at the repository root: [`../CITE_notebook.ipynb`](../CITE_notebook.ipynb).

It is self-contained and runs from either:

* the **repository root** (recommended): it finds `src/citenet.py`, `models/citenet_pretrained.pt`,
  `data/train.csv` and `data/train/`; the last cell saves `CITE_model.pt` at the root;
* the **participant kit root**: it falls back to `citenet.py`, `citenet_pretrained.pt`,
  `participant/train.csv` and `participant/train/`.

## Contents

1. Data loading, class counts and the fixed 80/20 split.
2. Starter baseline (8 epochs, no augmentation).
3. Camera-robust augmentation functions.
4. Final recipe on the 80/20 split with learning curves and confusion matrix.
5. All-data training, SWA over the last 5 epochs, BatchNorm recalibration, and the final
   `CITE_model.pt` save with a strict-load self-check.

The notebook mirrors `src/training.py` and `src/train.py`; the submitted checkpoint was produced by the
same recipe.
