# Air Passengers Forecast

Forecast monthly airline passengers with calendar and lag features. The
project builds a supervised one-step-ahead forecasting problem from the
classic 1949-1960 AirPassengers series, compares ridge regression and random
forest under expanding-window cross-validation, and benchmarks them against a
seasonal-naive baseline.

## Dataset

144 monthly observations from January 1949 to December 1960, bundled as
`data/airline-passengers.csv`. After 12-month lags are constructed, 132
supervised rows remain; the final 24 months are held out chronologically.
See [`data/README.md`](data/README.md).

## Results

**Best model: `ridge`** — expanding-window CV RMSE **21.585**, hold-out RMSE
**19.9**, MAE **15.9**, R2 **0.929**.

| Model | CV RMSE | CV MAE | CV R2 |
|---|---:|---:|---:|
| `ridge` | **21.59** | 18.14 | 0.700 |
| `linear_regression` | 24.31 | 21.05 | 0.619 |
| `random_forest` | 40.66 | 31.45 | -0.010 |

Hold-out comparison (last 24 months, never used in fitting or selection):

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| `ridge` | **19.9** | **15.9** | **0.929** |
| Seasonal naive (t-12) | 50.0 | 47.6 | 0.552 |

The seasonal-naive baseline captures the annual cycle but misses the growth
trend; the lagged ridge model captures both.

## Features

`trend`, `month_sin`, `month_cos`, `lag_1`, `lag_2`, `lag_12`,
`rolling_mean_3`, `rolling_mean_12`. All lags and rolling means are shifted so
only information available before the target month is used.

## Project structure

```
AirPassengersForecast/
├── data/airline-passengers.csv
├── src/
│   ├── config.py
│   ├── data.py                # loading + lag/calendar features
│   ├── models.py              # linear, ridge, random forest
│   ├── modeling.py            # time-series CV, metrics, forecast plots
│   ├── train.py               # chronological split -> forecast -> persist
│   └── predict.py             # forecast rows from a history CSV
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd AirPassengersForecast
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --horizon 24 --splits 4
python -m src.predict --input data/airline-passengers.csv
```

The forecasting CLI rebuilds lags from the supplied history and appends
`predicted_Passengers` for every row with a complete feature window.

## Methodology

1. Parse the month column, sort chronologically, and validate the series.
2. Engineer trend, cyclical month encodings, lags 1/2/12, and trailing
   rolling means (all shifted to avoid leakage).
3. Drop the first 12 rows where 12-month lags are unavailable.
4. Compare models with a `TimeSeriesSplit` expanding window on the training
   portion only.
5. Hold out the last 24 months, select by CV RMSE, refit, and evaluate against
   the seasonal-naive baseline.
6. Persist the model bundle with its feature contract and write a forecast
   plot plus per-month predictions.

## Outputs

- `results/metrics.json` — split metadata, CV table, test and baseline
  metrics.
- `results/models/best_model.joblib` — fitted model + feature list.
- `results/predictions_test.csv` — Month, observed, predicted, and baseline.
- `results/figures/model_comparison.png`, `forecast.png`, `residuals.png`.

## Testing

```bash
python -m pytest
```

Five tests cover chronological loading, path-based CSV parsing, exact lag
alignment, metric correctness, and expanding-window CV smoke behaviour.

## Limitations

The series has only 144 months, so the model is intentionally simple.
One-step-ahead features are used for the hold-out evaluation; true multi-step
forecasting would require recursive prediction or direct multi-horizon
targets. No external regressors (holidays, capacity, fares) are included.
