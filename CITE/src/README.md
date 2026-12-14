# Source

| Module | Purpose |
|---|---|
| `citenet.py` | supplied CITE-Net architecture and `preprocess()`, unmodified |
| `paths.py` | single source of truth for data/model/results paths |
| `training.py` | dataset loading, augmentation, camera shift, loss, training/eval utilities |
| `train.py` | final all-data 22-epoch SWA training → `CITE_model.pt` |
| `evaluate.py` | final + candidate metrics, comparison table, confusion/per-class plots |
| `audit.py` | MD5/perceptual duplicate audit, split check, hashes |
| `cross_validate.py` | resumable stratified 5-fold CV with per-fold checkpoints |

## Commands

```bash
python src/train.py --epochs 22 --swa-last 5
python src/evaluate.py
python src/audit.py
python src/cross_validate.py --folds 5 --epochs 22
```

All scripts are run from the repository root. `paths.py` resolves `data/`, `models/`, `results/` and
`CITE_model.pt`.

## Key functions

* `training.load_split(csv_path, root)` → `(X, y, rows)` with fixed preprocessing.
* `training.augment(x, cfg)` → camera-robust batch augmentation.
* `training.camera_shift(x, seed)` → evaluation-only test-camera simulation.
* `training.train_one(...)` → one fold/run with early stopping on shifted validation.
* `training.finalize_swa(...)` → BN recalibration of an averaged state dict.
* `training.predict(model, x)` → batched argmax.
* `training.macro_metrics(...)` → precision/recall/F1.

See [`../docs/03_ARCHITECTURE.md`](../docs/03_ARCHITECTURE.md),
[`../docs/04_TRAINING.md`](../docs/04_TRAINING.md) and
[`../docs/05_AUGMENTATION.md`](../docs/05_AUGMENTATION.md).
