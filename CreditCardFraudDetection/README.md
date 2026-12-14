# Credit Card Fraud Detection

Flag fraudulent transactions in a highly imbalanced synthetic card stream.

This is one of the repository's self-contained mini ML projects. It ships with validated data loading, a real model benchmark (no fake progress bars), a saved model bundle, batch prediction, tests, and generated plots.

## Dataset

20,000 rows. See [`data/README.md`](data/README.md) for the source. Seven behavioural features (amount, hour, distance, velocity, foreign flag, card-present flag, account age) come from a reproducible latent-risk generator; models use balanced class weights to counter the 2.5% fraud rate.

## Results

**Best model: `random_forest`** — 5-fold CV macro F1 **0.7265**, hold-out accuracy **0.9650** (ROC AUC 0.9189).

### Cross-validation (training split)

| Rank | Model | Accuracy | Macro F1 | ROC AUC | Average precision |
|---:|---|---:|---:|---:|---:|
| 1 | `random_forest` | 0.9695 | 0.7265 | 0.9344 | 0.4426 |
| 2 | `hist_gradient_boosting` | 0.9207 | 0.6419 | 0.9325 | 0.4462 |
| 3 | `logistic_regression` | 0.8777 | 0.5988 | 0.9406 | 0.4255 |

### Hold-out test

| Accuracy | Precision (macro) | Recall (macro) | Macro F1 | ROC AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.9650 | 0.6630 | 0.6908 | 0.6757 | 0.9189 | 0.3959 |

The winner is chosen by mean CV macro F1 on the training split only; the hold-out rows are untouched until the final evaluation. Macro F1 is the selection metric because it weights every class equally, which matters for binary and multiclass targets alike.

## Project structure

```
CreditCardFraudDetection/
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
cd CreditCardFraudDetection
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
- Stratified 80/20 split, 5-fold stratified CV on the training rows, three classifiers compared on macro F1, then the best model is refit and evaluated once on the hold-out set. ROC AUC and average precision are reported because accuracy is misleading under heavy imbalance.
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

The data is synthetic. Accuracy is dominated by the majority class, and a real fraud system would additionally tune the decision threshold and monitor precision at a fixed alert budget.
