# Wine Type Classifier

Classify wines into three grape cultivars from 13 physicochemical measurements.
The pipeline benchmarks three classifiers with stratified cross-validation,
selects the winner by macro F1, and saves a reusable prediction bundle.

## Dataset

The Wine dataset ships with scikit-learn (`load_wine`): **178 samples**,
13 numeric features (alcohol, phenols, colour intensity, proline, ...), and
three balanced cultivar classes. No download is required. See
[`data/README.md`](data/README.md).

## Results

**Best model: `random_forest`** — 5-fold CV macro F1 **0.9789**, hold-out
accuracy and macro F1 **1.0000** (36 unseen samples).

### Cross-validation (training split)

| Rank | Model | Accuracy | Macro F1 |
|---:|---|---:|---:|
| 1 | `random_forest` | 0.9791 | **0.9789** |
| 2 | `logistic_regression` | 0.9722 | 0.9723 |
| 3 | `hist_gradient_boosting` | 0.9650 | 0.9662 |

### Hold-out test

| Accuracy | Precision (macro) | Recall (macro) | Macro F1 |
|---:|---:|---:|---:|
| 1.0000 | 1.0000 | 1.0000 | 1.0000 |

With only 36 hold-out rows, a perfect score is plausible but optimistic; the
cross-validation numbers are the more reliable estimate.

## Project structure

```
WineTypeClassifier/
├── src/
│   ├── config.py
│   ├── data.py                # sklearn loader + feature/target access
│   ├── models.py              # logistic regression, random forest, HGB
│   ├── modeling.py            # CV, metrics, plots
│   ├── train.py
│   └── predict.py
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd WineTypeClassifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --folds 10 --test-size 0.25 --seed 7
python -m src.predict --input path/to/raw_wines.csv
```

The prediction input must contain the 13 feature columns; the output appends a
`predicted_wine_type` column.

## Methodology

1. Load the bundled sklearn dataset and map integer targets to cultivar names.
2. Stratified 80/20 split; 5-fold stratified CV on the training rows only.
3. Compare logistic regression, random forest, and histogram gradient boosting
   on macro F1.
4. Refit the winner on all training rows and evaluate once on the hold-out set.
5. Persist the model bundle with its feature contract.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`,
`results/predictions_test.csv`, `results/feature_importance.csv`, and figures
under `results/figures/` (model comparison, confusion matrix, importance).

## Testing

```bash
python -m pytest
```

Five tests cover dataset loading, numeric/complete features, the model zoo,
metric correctness, and a 2-fold CV smoke run.

## Limitations

The dataset is small, clean, and nearly linearly separable, so scores are high
and variance is large. It is a teaching benchmark, not a wine-authentication
system.
