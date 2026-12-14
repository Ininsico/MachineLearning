# Breast Cancer Diagnosis

Distinguish malignant from benign breast tumours using 30 cell-nucleus measurements.

This is one of the repository's self-contained mini ML projects. It ships with validated data loading, a real model benchmark (no fake progress bars), a saved model bundle, batch prediction, tests, and generated plots.

## Dataset

569 rows. See [`data/README.md`](data/README.md) for the source. All 30 numeric features are fed to the models unchanged.

## Results

**Best model: `logistic_regression`** — 5-fold CV macro F1 **0.9694**, hold-out accuracy **0.9737** (ROC AUC 0.9954).

### Cross-validation (training split)

| Rank | Model | Accuracy | Macro F1 | ROC AUC | Average precision |
|---:|---|---:|---:|---:|---:|
| 1 | `logistic_regression` | 0.9714 | 0.9694 | 0.9954 | — |
| 2 | `hist_gradient_boosting` | 0.9604 | 0.9573 | 0.9934 | — |
| 3 | `random_forest` | 0.9582 | 0.9551 | 0.9875 | — |

### Hold-out test

| Accuracy | Precision (macro) | Recall (macro) | Macro F1 | ROC AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.9737 | 0.9741 | 0.9692 | 0.9716 | 0.9954 | — |

The winner is chosen by mean CV macro F1 on the training split only; the hold-out rows are untouched until the final evaluation. Macro F1 is the selection metric because it weights every class equally, which matters for binary and multiclass targets alike.

## Project structure

```
BreastCancerDiagnosis/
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
cd BreastCancerDiagnosis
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
- Stratified 80/20 hold-out split, 5-fold stratified CV, three model families compared on macro F1, then the best model is refit and scored once on the hold-out set. ROC AUC and average precision are reported for the binary task.
- Persist the model bundle with its feature contract (`feature_columns`) so inference cannot silently reorder or drop features.
- Write `metrics.json`, `predictions_test.csv`, and figures for every run.

## Outputs

`results/metrics.json`, `results/models/best_model.joblib`, `results/predictions_test.csv`, `results/feature_importance.csv` (when the model exposes importances or coefficients), and figures under `results/figures/` (model comparison, confusion matrix, feature importance). All generated artifacts are gitignored and recreated by `python -m src.train`.

## Testing

```bash
python -m pytest
```

The suite checks that the dataset loads, features are numeric and complete, the model zoo contains the expected baselines, metrics behave correctly on perfect predictions, and 2-fold CV runs end-to-end on a stratified sample.

## Limitations

The Wisconsin dataset is small, single-source, and pre-segmented. It is not a substitute for clinical validation.
