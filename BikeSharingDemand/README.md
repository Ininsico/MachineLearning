# Bike Sharing Demand

Predict the total number of daily bike rentals from weather, season, and
calendar features. The pipeline compares four regressors with 5-fold CV and
evaluates the winner on a held-out set of days.

## Dataset

UCI Bike Sharing daily dataset (`data/day.csv`, **731 days**, 2011-2012).
Features: season, year, month, holiday, weekday, working day, weather
situation, temperature, feels-like temperature, humidity, and wind speed.
Target: `cnt`, the total daily rental count. The casual/registered breakdown
is excluded because the two columns sum to the target and would leak it.
See [`data/README.md`](data/README.md).

## Results

**Best model: `hist_gradient_boosting`** — 5-fold CV RMSE **695.15**, hold-out
RMSE **650.67**, MAE **439.49**, R2 **0.8944**.

### Cross-validation (training split)

| Rank | Model | RMSE | MAE | R2 |
|---:|---|---:|---:|---:|
| 1 | `hist_gradient_boosting` | **695.15** | 488.25 | **0.8625** |
| 2 | `random_forest` | 714.22 | 498.54 | 0.8573 |
| 3 | `ridge` | 893.63 | 653.64 | 0.7759 |
| 4 | `linear_regression` | 897.06 | 654.38 | 0.7743 |

### Hold-out test

| RMSE | MAE | R2 |
|---:|---:|---:|
| 650.67 | 439.49 | 0.8944 |

Ensembles beat linear models by a wide margin because demand responds
non-linearly to weather and season.

## Project structure

```
BikeSharingDemand/
├── data/day.csv               # bundled UCI daily data
├── src/
│   ├── config.py
│   ├── data.py                # loading + cyclical month/weekday features
│   ├── models.py
│   ├── modeling.py
│   ├── train.py
│   └── predict.py
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd BikeSharingDemand
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --folds 10 --test-size 0.25
python -m src.predict --input data/day.csv
```

Prediction expects the raw daily columns; `predicted_cnt` is appended.

## Methodology

1. Load the daily table and select 11 raw features.
2. Add cyclical month and weekday encodings so December wraps to January.
3. Split 80/20, run 5-fold CV on the training rows, and select by RMSE.
4. Refit the winner and evaluate RMSE, MAE, and R2 on hold-out days.
5. Persist the model bundle and write predictions and figures.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`,
`results/predictions_test.csv`, `results/feature_importance.csv`, and figures
(model comparison, predictions vs actual, residuals, importance).

## Testing

```bash
python -m pytest
```

Five tests cover schema loading, feature completeness, the model zoo, metric
correctness, and CV smoke behaviour on a 300-row sample.

## Limitations

Only two years of daily aggregates are available (731 rows), so the model
cannot capture hourly commute dynamics or long-term trends. Weather variables
are already normalised by the source, and the target is affected by events not
present in the data (roadworks, weather extremes, promotions).
