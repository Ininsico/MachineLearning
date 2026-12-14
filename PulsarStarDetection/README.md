# Pulsar Star Detection

Classify radio-signal candidates from the HTRU2 survey as **pulsars** or
non-pulsar noise. The pipeline compares three classifiers on 8 profile
statistics and reports precision, recall, F1, ROC AUC, and average precision
because pulsars are rare (~9% of candidates).

## Dataset

HTRU2 (`data/pulsar.csv`, **17,898 rows**, **1,639 pulsars / 16,259 noise**).
Eight features summarise the integrated pulse profile and the DM-SNR curve:
mean, standard deviation, skewness, and excess kurtosis for each. Retrieved
from OpenML dataset 45558 and committed. See [`data/README.md`](data/README.md).

## Results

**Best model: `random_forest`** — 5-fold CV macro F1 **0.9316**, hold-out
accuracy **0.9777**, macro F1 **0.9341**, ROC AUC **0.9698**, average
precision **0.9290**.

### Cross-validation (training split)

| Rank | Model | Accuracy | Macro F1 | ROC AUC | Average precision |
|---:|---|---:|---:|---:|---:|
| 1 | `random_forest` | 0.9770 | **0.9316** | 0.9749 | 0.9266 |
| 2 | `hist_gradient_boosting` | 0.9723 | 0.9213 | 0.9780 | 0.9266 |
| 3 | `logistic_regression` | 0.9687 | 0.9123 | 0.9770 | 0.9229 |

### Hold-out test

| Accuracy | Precision (macro) | Recall (macro) | Macro F1 | ROC AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.9777 | 0.9262 | 0.9425 | 0.9341 | 0.9698 | 0.9290 |

Accuracy alone is misleading here: always predicting "noise" already scores
90.8%. Macro F1, ROC AUC, and average precision show that the model separates
the rare pulsar class well.

## Project structure

```
PulsarStarDetection/
├── data/pulsar.csv            # bundled HTRU2 data
├── src/
│   ├── config.py
│   ├── data.py
│   ├── models.py              # balanced class weights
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
cd PulsarStarDetection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --seed 7
python -m src.predict --input data/pulsar.csv
```

Prediction expects the eight signal-statistic columns; `predicted_pulsar` is
appended.

## Methodology

1. Load and validate the HTRU2 table.
2. Stratified 80/20 split, 5-fold stratified CV on training rows.
3. Compare logistic regression, random forest, and histogram gradient boosting,
   all with balanced class weights to counter the 9% positive rate.
4. Select by macro F1, refit, and evaluate on hold-out candidates with ROC AUC
   and average precision in addition to F1.
5. Persist the model bundle and write predictions, importances, and plots.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`,
`results/predictions_test.csv`, `results/feature_importance.csv`, and figures
(model comparison, confusion matrix, importance).

## Testing

```bash
python -m pytest
```

Five tests cover dataset loading, numeric/complete features, the model zoo,
metric correctness, and a 2-fold CV smoke run on a class-stratified sample.

## Limitations

HTRU2 is a curated candidate set from one survey pipeline; real deployments
face stronger class imbalance, drifting noise statistics, and non-stationary
instrument effects. The dataset is also pre-segmented, so it cannot assess the
upstream detection stage.
