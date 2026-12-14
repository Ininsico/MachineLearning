# 09 — Reproducibility

## Environment

| Item | Value |
|---|---|
| OS | Windows |
| Python | 3.12.10 |
| CPU | Intel Core i7-1165G7, 4 cores / 8 threads |
| PyTorch | 2.14.0+cu126, CPU execution (`cuda.is_available() == False`) |
| NumPy | 2.5.1 |
| scikit-learn | 1.9.0 |
| Matplotlib | 3.11.1 |
| Flask | 3.1.3 |
| Threads | `torch.set_num_threads(8)` |

## Checksums

| File | SHA-256 |
|---|---|
| `CITE_model.pt` | `fc95b7221ca3b9593854ff9de065df95a895e999939b0d27c744cc443b3e51bd` |
| `models/citenet_pretrained.pt` | `098ee975e9331abc4f712138a140e0b91c9e639d230ad4906adc530573bc3922` |
| `src/citenet.py` | `a8b595faac197d94463368dee149c4a55f1fa9a56f7b3f013989e8af02eefdf8` |

`citenet.py` and the pretrained weights are the supplied files, unmodified.

## Commands

```bash
# 1. install
pip install -r requirements.txt

# 2. integrity audit -> results/audit.json
python src/audit.py

# 3. evaluate final model -> results/metrics.json, comparison.csv, figures
python src/evaluate.py

# 4. train the submitted model (CPU, 22 epochs, SWA)
python src/train.py --epochs 22 --swa-last 5

# 5. resumable 5-fold CV (fold 0 already in results/cv/)
python src/cross_validate.py --folds 5 --epochs 22

# 6. tests
python -m pytest tests -q

# 7. figures
python scripts/make_figures.py

# 8. live server
python server/app.py
```

## Expected outputs

| Command | Output |
|---|---|
| `python src/audit.py` | `results/audit.json`; 0 duplicates, 0 >0.99 pairs, split 432/108 |
| `python src/evaluate.py` | test macro F1 0.9833, gap 0.0150, FINAL 0.9836; `results/metrics.json`, `comparison.csv`, plots |
| `python -m pytest tests -q` | 19 passed |
| `python scripts/make_figures.py` | 13 figures in `results/figures/` |
| `python server/app.py` | UI at `http://127.0.0.1:5000` |

## Runtimes on this machine

| Task | Time |
|---|---:|
| Full-data training, 22 epochs + SWA | ~11 min |
| 80/20 training, 22 epochs | ~11.5 min |
| CV fold 0 training + evaluation | ~5.4 min compute |
| `src/evaluate.py` (4 checkpoints × 1440 images) | ~30 s |
| `src/audit.py` (1440 images + 540×900 similarity) | ~10 s |
| `pytest` (19 tests, includes full test inference) | ~17 s |
| `scripts/make_figures.py` | ~30 s |

## Determinism

Python `random`, NumPy and PyTorch are seeded with 0 at the start of each training run. The data order
and augmentation draws are reproducible. CPU thread reduction order can introduce small numerical
variation; the saved `CITE_model.pt` is the fixed artifact, and `tests/test_metrics.py` recomputes its
reported metrics from the saved state to guarantee the numbers match the file.

## Data and archive

* `data/train/` and `data/train.csv` are the supplied 540 training images.
* `data/test_private/` is the local judge kit (900 images + labels). It is used only for evaluation and
  the server's sample button.
* `archive/` contains the original participant/judges kit zips for provenance.

## What is not reproducible without the kit

The 900 held-out images are specific to the provided judge kit. The training code and the submitted
state dict are complete; re-running `src/train.py` regenerates the model from `data/train/` and
`models/citenet_pretrained.pt` alone.
