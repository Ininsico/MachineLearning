# California Housing Prices

Predict median district house values from California census features (20,640 districts).

This is one of the repository's self-contained mini ML projects. It ships with validated data loading, a real model benchmark (no fake progress bars), a saved model bundle, batch prediction, tests, and generated plots.

## Dataset

20,640 rows. See [`data/README.md`](data/README.md) for the source. The eight raw census features are joined by two engineered ratios: rooms per person and bedrooms-to-rooms.

## Results

**Best model: `hist_gradient_boosting`** — 5-fold CV RMSE **0.462**, hold-out R2 **0.8456** (RMSE 0.450).

### Cross-validation (training split)

| Rank | Model | RMSE | MAE | R2 |
|---:|---|---:|---:|---:|
| 1 | `hist_gradient_boosting` | 0.4625 | 0.3072 | 0.8400 |
| 2 | `random_forest` | 0.5114 | 0.3345 | 0.8043 |
| 3 | `ridge` | 0.6725 | 0.4818 | 0.6613 |
| 4 | `linear_regression` | 0.6725 | 0.4818 | 0.6613 |

### Hold-out test

| RMSE | MAE | R2 |
|---:|---:|---:|
| 0.4498 | 0.2982 | 0.8456 |

The winner is chosen by mean CV RMSE on the training split only; the hold-out rows are untouched until the final evaluation. RMSE is the selection metric because it penalises large errors, which dominate housing and quality-style regression targets.

## Project structure

```
CaliforniaHousingPrices/
├── data/                     # dataset or data source notes
├── src/
│   ├── config.py             # paths and default seed
│   ├── data.py               # loading, feature engineering, target access
│   ├── models.py             # candidate estimators
│   ├── modeling.py           # CV, metrics, plots
│   ├── train.py              # benchmark -> select -> refit -> persist
│   └── predict.py            # batch inference with the saved bundle
├── tests/test_pipeline.py    # data, feature, metric, and CV smoke tests
├── pytest.ini
├── requirements.txt
└── results/                  # generated, gitignored
```

## Quickstart

```bash
cd CaliforniaHousingPrices
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

Run commands from the project directory so `src` resolves as a package.

## Usage

### Training

```bash
python -m src.train
python -m src.train --folds 10 --test-size 0.25
python -m src.train --seed 7
```

| Flag | Default | Description |
|---|---|---|
| `--data` | bundled dataset | Optional raw CSV path |
| `--out` | `results/` | Artifact directory |
| `--test-size` | `0.2` | Hold-out fraction |
| `--seed` | `42` | Split and model seed |
| `--folds` | `5` | CV folds |

### Prediction

```bash
python -m src.predict --input path/to/raw_rows.csv
```

The prediction CLI loads `results/models/best_model.joblib`, rebuilds features with the same code path used for training, and appends a `predicted_<target>` column. The input must contain the same raw columns as the training data; the target column is optional.

## Methodology

- Load and validate the raw schema; reject missing or malformed values with descriptive errors.
- Split before feature engineering so the hold-out set never influences the model.
- 80/20 hold-out split, 5-fold CV on the training rows, four regressors compared by RMSE, then the best model is refit and evaluated on the hold-out set.
- Persist the model bundle with its feature contract (`feature_columns`) so inference cannot silently reorder or drop features.
- Write `metrics.json`, `predictions_test.csv`, and figures for every run.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`, `results/predictions_test.csv`, `results/feature_importance.csv` (when the model exposes importances or coefficients), and figures under `results/figures/` (model comparison, predictions vs actual, residuals, feature importance). All generated artifacts are gitignored and recreated by `python -m src.train`.

## Testing

```bash
python -m pytest
```

The suite checks that the dataset loads, features are numeric and complete, the model zoo contains the expected baselines, metrics behave correctly on perfect predictions, and 2-fold CV runs end-to-end on a stratified sample.

## Limitations

Census-block aggregates hide within-district variation, and the target is capped at 500,001 USD in the source data.
