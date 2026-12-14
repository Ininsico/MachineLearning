# 02 — Data, split and integrity

## Layout

| Path | Contents |
|---|---|
| `data/train.csv` | `image,label`; image paths are relative to `data/` (`train/train_0000.png`) |
| `data/train/` | 540 supplied PNGs, 96×96, RGB |
| `data/test_private/test_labels.csv` | `image,label`; paths relative to `data/test_private/` |
| `data/test_private/test/` | 900 judge-kit PNGs, 96×96, 150/class |

`data/test_private/` is the local judge kit. It is used **only** by `src/evaluate.py`,
`scripts/make_figures.py` and the server's “try a held-out image” button. No training script imports it.

![Class samples](../results/figures/class_samples.png)

![Class distribution](../results/figures/data_distribution.png)

## Preprocessing (fixed, supplied)

```python
Image.open(path).convert("RGB").resize((96, 96))
arr = np.asarray(image, np.float32) / 255.0          # [0, 1]
x = (arr - 0.5) / 0.25                               # roughly [-2, 2]
# stack to (N, 3, 96, 96)
```

There is no mean/std computation from the dataset, no grayscale conversion and no resizing policy other
than the supplied `preprocess()`. The same transformation is used for train, validation, test, the
server and Grad-CAM.

## Fixed 80/20 split

```python
train_test_split(np.arange(540), test_size=0.2, random_state=0, stratify=y)
```

| Split | Images | Per-class counts |
|---|---:|---|
| train | 432 | healthy 120, rust 88, leaf_spot 72, blight 60, powdery_mildew 52, mosaic 40 |
| validation | 108 | healthy 30, rust 22, leaf_spot 18, blight 15, powdery_mildew 13, mosaic 10 |

The split is disjoint (`overlap = 0`) and stratified (each class keeps ~20%). It is the starter
notebook's split, so the baseline and the final recipe are compared on exactly the same 108 images.
Hyperparameters, the epoch count and early stopping were fixed on this split.

## Camera shift

The hidden test uses a different camera. The observed shift is modelled explicitly:

* exposure multiplied by `U(0.62, 1.15)`;
* red channel gain `U(1.00, 1.15)`, green `1.0`, blue `U(0.82, 0.97)` (a warmer cast);
* Gaussian blur radius `U(0.5, 1.2)` with 45% probability;
* sensor noise with σ `U(0.03, 0.12)` in normalised units;
* different backgrounds.

In normalised space, a raw-pixel scale `s` maps to `x·s + 2(s−1)`, and a per-channel gain `g` maps to
`x·g + 2(g−1)`. The validation metric uses two copies with seeds 101/102 for early stopping and two
independent copies with seeds 201/202 for the reported numbers.

## Integrity audit

`python src/audit.py` writes `results/audit.json`.

| Check | Result |
|---|---|
| Exact byte-identical train/test files (MD5) | **0** |
| Perceptual vectors | 32×32 RGB, per-image standardised, cosine |
| Max test→train cosine similarity | **0.9688** |
| Test images with a train neighbour > 0.99 | **0** |
| Test images with a train neighbour > 0.95 | 8 / 900 |
| 80/20 split overlap | **0** |
| Image sizes | all 96×96 |

![Similarity histogram](../results/figures/similarity_hist.png)

The closest train/test pairs share ordinary leaf shape and background colour, not pixels. There is no
duplicate leakage.
