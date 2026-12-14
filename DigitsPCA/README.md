# PCA on Handwritten Digits

Dimensionality-reduction study on the 8x8 handwritten digits dataset. It
measures how many principal components are needed to retain 95% of the
variance, visualises the first two components, tracks reconstruction error,
and benchmarks logistic regression on raw pixels versus PCA features.

## Dataset

The UCI digits dataset ships with scikit-learn (`load_digits`): **1,797
images** of 8x8 grayscale pixels (64 features) across 10 digit classes. No
download is required. See [`data/README.md`](data/README.md).

## Results

- **40 components** retain **95.08%** of the variance (down from 64 features).
- Downstream logistic-regression accuracy (5-fold CV):

| Representation | Components | CV accuracy |
|---|---:|---:|
| Raw pixels | 64 | **0.9711** |
| PCA (95% variance) | 40 | 0.9677 |
| PCA (2D) | 2 | 0.5492 |

- Reconstruction MSE (standardised space): 0.747 at 2 components, 0.392 at 10,
  0.197 at 20, 0.047 at 40, and ~0 at 64.

PCA at 95% variance loses only **0.34 accuracy points** while removing 24 of 64
features. The 2D projection retains just 21.6% of variance and is useful for
visualisation, not classification.

## Project structure

```
DigitsPCA/
├── src/
│   ├── config.py
│   ├── data.py                # sklearn loader + 64 pixel features
│   ├── train.py               # PCA analysis + downstream benchmark
│   └── predict.py
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd DigitsPCA
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --variance 0.99 --seed 7
python -m src.predict --input path/to/raw_digits.csv
```

Prediction runs the saved scaler -> PCA -> logistic-regression pipeline and
appends `predicted_digit`.

## Methodology

1. Load 64 pixel features and standardise them.
2. Fit PCA selecting enough components for the variance target (95%).
3. Sweep 2, 5, 10, 20, 40, and 64 components to measure reconstruction MSE.
4. Benchmark logistic regression with 5-fold CV on raw pixels, PCA-95%, and
   two components, using the same folds.
5. Fit the final PCA pipeline and persist it with the feature contract.
6. Save the 2D projection for plotting and inspection.

## Outputs

`results/metrics.json`, `results/models/pca_pipeline.joblib`,
`results/projection_2d.csv`, and figures under `results/figures/`
(scree curve, 2D projection, reconstruction error).

## Testing

```bash
python -m pytest
```

Five tests cover dataset loading, numeric/complete features, PCA projection
shape and variance bounds, decreasing reconstruction error with more
components, and downstream pipeline fitting.

## Limitations

Digits is a small, clean, centred dataset; PCA behaviour here does not
generalise to natural images with translation and lighting variation. The
classifier is a linear baseline, and no nonlinear dimensionality reduction
(t-SNE, UMAP, autoencoders) is included.
