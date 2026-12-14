# Air Pollution Data Training

End-to-end regression pipeline that predicts the daily **Air Quality Index
(AQI)** from six pollutant measurements and calendar signals. The project
replaces the original single-file script with a validated, testable package:
data checks, feature engineering, a five-model benchmark with 5-fold
cross-validation, hold-out evaluation, plots, and a batch-prediction CLI.

## Highlights

- **Best model: XGBoost** — 5-fold CV RMSE **31.71** on the training split,
  hold-out test R² **0.942** (293 days).
- Five candidates compared on identical folds: linear regression, ridge,
  random forest, histogram gradient boosting, and XGBoost.
- Honest time-series option: `--split temporal` holds out the most recent
  20% of days instead of a random sample.
- 13 engineered features: raw pollutants, holiday flag, cyclical month and
  weekday encodings, weekend flag, and a PM2.5/PM10 ratio.
- 29 pytest tests covering validation, features, metrics, model bundles, and
  an end-to-end train → predict smoke test.

## Results

Default run (`python -m src.train`): shuffled 80/20 split, seed 42,
5-fold CV on the 1,168 training days.

| Rank | Model | CV RMSE | CV MAE | CV R² |
|---:|---|---:|---:|---:|
| 1 | `xgboost` | **31.71 ± 3.56** | 21.86 | **0.909** |
| 2 | `random_forest` | 31.73 ± 3.79 | 21.26 | 0.909 |
| 3 | `hist_gradient_boosting` | 32.51 ± 3.27 | 22.50 | 0.905 |
| 4 | `ridge` | 39.53 ± 6.76 | 26.90 | 0.855 |
| 5 | `linear_regression` | 39.54 ± 6.77 | 26.89 | 0.855 |

Hold-out test (293 unseen days, XGBoost):

| RMSE | MAE | R² |
|---:|---:|---:|
| 27.51 | 18.28 | 0.9417 |

Robustness check (`--split temporal`, train on 2021 – mid-2024, test on the
final 292 days): XGBoost again ranks first with CV RMSE 30.25 and hold-out
RMSE 36.91, R² 0.870. The higher error is expected — the model must
extrapolate to a future period instead of interpolating across random days.

Feature importance is dominated by particulates: **PM10 (51%)**, **PM2.5
(32%)**, with month seasonality and the PM ratio contributing most of the
remainder. This aligns with the raw correlations (PM10–AQI 0.90, PM2.5–AQI
0.80) and is consistent with AQI being largely derived from measured
pollutant concentrations.

## Dataset

`data/final_dataset.csv` — 1,461 daily records, 2021-01-01 to 2024-12-31,
no missing values.

| Column | Meaning |
|---|---|
| `Date` | Day of month (1–31) |
| `Month`, `Year` | Calendar month (1–12) and year |
| `Days` | ISO weekday (1 = Monday … 7 = Sunday) |
| `Holidays_Count` | Public-holiday flag (0/1) |
| `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `Ozone` | Daily pollutant concentrations |
| `AQI` | Target — Air Quality Index (19–500, mean 202) |

`Date`/`Month`/`Year` are combined into a real datetime index during
loading; calendar columns are validated (month 1–12, weekday 1–7, valid
dates, no duplicates) before training.

## Project structure

```
AirPollutionDataTraining/
├── data/
│   └── final_dataset.csv        # committed (76 KB) for reproducibility
├── src/
│   ├── config.py                # paths, column lists, default hyper-parameters
│   ├── data.py                  # load, validate, datetime index, splits
│   ├── features.py              # feature engineering + target access
│   ├── models.py                # model zoo + optional randomized tuning
│   ├── evaluation.py            # metrics, CV loop, all plots
│   ├── train.py                 # CLI: benchmark, select, refit, save artifacts
│   └── predict.py               # CLI: batch inference from a saved bundle
├── tests/                       # 29 pytest tests
├── pytest.ini
├── requirements.txt
└── results/                     # generated, gitignored
```

## Quickstart

```bash
cd AirPollutionDataTraining
python -m venv .venv
.venv\Scripts\activate           # Windows (source .venv/bin/activate on POSIX)
pip install -r requirements.txt

python -m src.train              # benchmark all models + save artifacts
python -m pytest                 # run the test suite
```

Run commands from the project directory; `src` is imported as a package.

## Usage

### Training

```bash
python -m src.train
python -m src.train --split temporal
python -m src.train --models xgboost,random_forest --folds 10
python -m src.train --tune --tune-iter 25
```

| Flag | Default | Description |
|---|---|---|
| `--data` | `data/final_dataset.csv` | Raw CSV input |
| `--out` | `results/` | Artifact directory |
| `--test-size` | `0.2` | Hold-out fraction |
| `--seed` | `42` | Split/model seed |
| `--folds` | `5` | CV folds |
| `--split` | `random` | `random` or `temporal` (last N days) |
| `--models` | all | Comma-separated subset |
| `--tune` | off | Randomized hyper-parameter search (RF/HGB/XGB) |
| `--tune-iter` | `15` | Search iterations per model |

The best model is selected by mean CV RMSE on the training split, refit on
all training rows, and evaluated once on the untouched hold-out set.

### Prediction

```bash
python -m src.predict --input data/final_dataset.csv
python -m src.predict --input new_days.csv --output results/new_predictions.csv
```

`predict` loads `results/models/best_model.joblib`, rebuilds features with the
same code path used in training, and appends a `predicted_AQI` column. The
input must contain the same raw columns as the training data (the `AQI`
column is optional for inference).

## Outputs

Each training run writes:

| Path | Contents |
|---|---|
| `results/metrics.json` | Dataset metadata, CV table, best model, test metrics |
| `results/models/best_model.joblib` | Model bundle + feature contract + metadata |
| `results/predictions_test.csv` | Observed vs predicted AQI with residuals |
| `results/feature_importance.csv` | Ranked importances for the best model |
| `results/figures/model_comparison.png` | CV RMSE with error bars |
| `results/figures/predictions_vs_actual.png` | Hold-out scatter with y = x |
| `results/figures/residuals.png` | Residual distribution and bias check |
| `results/figures/feature_importance.png` | Importance bar chart |
| `results/figures/correlation_heatmap.png` | Raw measurement correlations |

Generated artifacts are gitignored; rerun the training command to recreate
them.

## Methodology

1. **Validate** the schema, calendar consistency, duplicate dates, and
   non-negativity before any modelling.
2. **Split** first (random or temporal) so no test information leaks into
   feature construction.
3. **Engineer** row-wise features — the transform is stateless and shared by
   training and inference:
   - cyclical `month_sin/cos` and `dow_sin/cos` encodings,
   - `is_weekend` (ISO weekday ≥ 6),
   - `pm25_pm10_ratio = PM2.5 / PM10` (clipped denominator).
4. **Benchmark** all candidates with shuffled K-fold CV on the training split
   only, using RMSE as the selection metric.
5. **Refit** the winner on the full training split and evaluate once on the
   hold-out set (RMSE, MAE, R²).
6. **Persist** the bundle (model + feature order + metadata) for inference.

Optional `--tune` runs `RandomizedSearchCV` with fixed search spaces for the
tree models; linear models are not tuned.

## Testing

```bash
python -m pytest
```

```
29 passed
```

Coverage includes: schema/date/duplicate validation, both split strategies,
feature definitions (cyclical bounds, weekend flag, PM ratio), metric edge
cases, model-zoo selection, joblib bundle round-trip, and a full
train → save → predict integration test on a synthetic dataset.

## Design notes and limitations

- **Why benchmark instead of one model:** the original script trained a single
  linear regression. Tree ensembles cut CV RMSE by ~8 points (31.7 vs 39.5)
  because AQI responds non-linearly to co-located pollutants.
- **No leakage:** the test set is never used for model selection; tuning and
  CV happen strictly inside the training split.
- **No fake progress bars:** earlier iterations simulated training progress
  with `sleep()`. This pipeline prints real dataset sizes, the actual CV
  table, and measured hold-out metrics.
- **Limitations:** one location/source, no meteorological inputs (wind,
  temperature, humidity), no lag/rolling features, and no prediction
  intervals. The random split flatters the model relative to true forecasting
  — use `--split temporal` for a conservative estimate.
