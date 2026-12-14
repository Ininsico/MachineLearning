# Heart Disease Risk

Predict the presence of heart disease from the UCI Cleveland clinical dataset.

This is one of the repository's self-contained mini ML projects. It ships with validated data loading, a real model benchmark (no fake progress bars), a saved model bundle, batch prediction, tests, and generated plots.

## Dataset

297 rows. See [`data/README.md`](data/README.md) for the source. The original 0-4 severity target is binarised, the two columns with missing values are dropped, and the 13 clinical features are used numerically.

## Results

**Best model: `logistic_regression`** — 5-fold CV macro F1 **0.8196**, hold-out accuracy **0.8333** (ROC AUC 0.9498).

### Cross-validation (training split)

| Rank | Model | Accuracy | Macro F1 | ROC AUC | Average precision |
|---:|---|---:|---:|---:|---:|
| 1 | `logistic_regression` | 0.8227 | 0.8196 | 0.8698 | 0.8687 |
| 2 | `random_forest` | 0.8144 | 0.8089 | 0.8911 | 0.8867 |
| 3 | `hist_gradient_boosting` | 0.7848 | 0.7816 | 0.8710 | 0.8737 |

### Hold-out test

| Accuracy | Precision (macro) | Recall (macro) | Macro F1 | ROC AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.8333 | 0.8348 | 0.8304 | 0.8316 | 0.9498 | 0.9368 |

The winner is chosen by mean CV macro F1 on the training split only; the hold-out rows are untouched until the final evaluation. Macro F1 is the selection metric because it weights every class equally, which matters for binary and multiclass targets alike.

## Project structure

```
HeartDiseaseRisk/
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
cd HeartDiseaseRisk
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
- Stratified 80/20 split, 5-fold stratified CV on the training rows, three classifiers compared on macro F1, then the best model is refit and scored on hold-out data.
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

The dataset has only 303 rows from a single hospital. Categorical clinical codes are treated as numeric, which is acceptable for tree models but constrains linear models.
