# Student Performance

Predict a Portuguese student's final grade (`G3`, 0-20) from demographic,
family, and study-habit features. The intermediate grades `G1` and `G2` are
deliberately excluded so the task reflects background factors rather than
prior exam results.

## Dataset

UCI Student Performance dataset, Portuguese language course
(`data/student-por.csv`, **649 students**). Features include school, sex, age,
parents' education and jobs, travel/study time, failures, family relations,
social habits, health, and absences. The target is the final grade `G3`; see
[`data/README.md`](data/README.md).

## Results

**Best model: `random_forest`** — 5-fold CV RMSE **2.685**, hold-out RMSE
**2.795**, MAE **2.052**, R2 **0.199**.

### Cross-validation (training split)

| Rank | Model | RMSE | MAE | R2 |
|---:|---|---:|---:|---:|
| 1 | `random_forest` | **2.685** | 1.990 | **0.290** |
| 2 | `ridge` | 2.789 | 2.044 | 0.226 |
| 3 | `linear_regression` | 2.790 | 2.046 | 0.226 |
| 4 | `hist_gradient_boosting` | 2.827 | 2.122 | 0.203 |

### Hold-out test

| RMSE | MAE | R2 |
|---:|---:|---:|
| 2.795 | 2.052 | 0.199 |

The modest R2 is expected: background variables explain only part of grade
variance once prior grades are removed.

## Project structure

```
StudentPerformance/
├── data/student-por.csv       # bundled UCI data
├── src/
│   ├── config.py
│   ├── data.py                # one-hot categoricals + numeric features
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
cd StudentPerformance
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --seed 7
python -m src.predict --input data/student-por.csv
```

Prediction expects the raw student columns; `predicted_G3` is appended.

## Methodology

1. Load the CSV and keep the 13 numeric background features.
2. One-hot encode 17 categorical columns (`drop_first=True`) for a 39-column
   feature frame.
3. 80/20 split by rows, 5-fold CV on the training portion, selection by RMSE.
4. Refit the winner and report RMSE, MAE, and R2 on the hold-out students.
5. Persist the model bundle with its feature contract.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`,
`results/predictions_test.csv`, `results/feature_importance.csv`, and figures
under `results/figures/`.

## Testing

```bash
python -m pytest
```

Five tests cover dataset loading, numeric/complete features after encoding,
the model zoo, metric correctness, and CV smoke behaviour.

## Limitations

Students come from one region and two Portuguese schools, so the model does not
transfer across education systems. Absences and failures are self-reported in
the original survey, and excluding `G1`/`G2` removes the strongest predictors
by design; the result is a study of background effects, not grade forecasting.
