# Diabetes Progression

Regress one-year diabetes disease progression from ten baseline clinical variables.

This is one of the repository's self-contained mini ML projects. It ships with validated data loading, a real model benchmark (no fake progress bars), a saved model bundle, batch prediction, tests, and generated plots.

## Dataset

442 rows. See [`data/README.md`](data/README.md) for the source. The ten baseline predictors are used as-is; the target is a continuous progression score.

## Results

**Best model: `ridge`** — 5-fold CV RMSE **55.374**, hold-out R2 **0.4541** (RMSE 53.777).

### Cross-validation (training split)

| Rank | Model | RMSE | MAE | R2 |
|---:|---|---:|---:|---:|
| 1 | `ridge` | 55.3742 | 44.9989 | 0.4808 |
| 2 | `linear_regression` | 55.3946 | 45.0482 | 0.4804 |
| 3 | `random_forest` | 58.3465 | 47.9506 | 0.4207 |
| 4 | `hist_gradient_boosting` | 61.0805 | 48.9808 | 0.3633 |

### Hold-out test

| RMSE | MAE | R2 |
|---:|---:|---:|
| 53.7775 | 42.8120 | 0.4541 |

The winner is chosen by mean CV RMSE on the training split only; the hold-out rows are untouched until the final evaluation. RMSE is the selection metric because it penalises large errors, which dominate housing and quality-style regression targets.

## Project structure

```
DiabetesProgression/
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
cd DiabetesProgression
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
- 80/20 hold-out split, 5-fold CV on the training rows, four regressors compared by RMSE, then the best model is refit and evaluated on the hold-out set with RMSE, MAE, and R2.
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

Only 442 patients and one disease cohort; the modest hold-out R2 reflects genuinely incomplete signal rather than a tuned pipeline.
