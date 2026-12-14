# SMS Spam Detector

Classify SMS messages as **ham** or **spam** with TF-IDF text features and
three classic text classifiers. The project compares naive Bayes, logistic
regression, and a linear SVM under stratified cross-validation, explains the
winner through its most spam-indicative tokens, and ships a batch-prediction
CLI.

## Dataset

5,572 labelled messages (4,825 ham, 747 spam) from the UCI SMS Spam
Collection, converted to `data/sms_spam.csv` with `label,message` columns.
See [`data/README.md`](data/README.md).

## Results

**Best model: `linear_svc`** — 5-fold CV spam F1 **0.9376**, hold-out accuracy
**0.9812**, precision **0.9444**, recall **0.9128**, F1 **0.9283**,
ROC AUC **0.9888**, average precision **0.9687**.

### Cross-validation (training split)

| Rank | Model | Accuracy | Spam precision | Spam recall | Spam F1 | ROC AUC | Average precision |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `linear_svc` | 0.9836 | 0.9584 | 0.9180 | **0.9376** | 0.9940 | 0.9775 |
| 2 | `logistic_regression` | 0.9809 | 0.9329 | 0.9247 | 0.9286 | 0.9926 | 0.9703 |
| 3 | `naive_bayes` | 0.9704 | 0.9978 | 0.7809 | 0.8759 | 0.9876 | 0.9656 |

The naive Bayes model has near-perfect precision but misses one in five spam
messages; the linear SVM gives the best precision/recall balance.

### Hold-out test

| Accuracy | Precision | Recall | F1 | ROC AUC | Average precision |
|---:|---:|---:|---:|---:|---:|
| 0.9812 | 0.9444 | 0.9128 | 0.9283 | 0.9888 | 0.9687 |

## Project structure

```
SmsSpamDetector/
├── data/sms_spam.csv          # bundled labelled messages
├── src/
│   ├── config.py
│   ├── data.py                # loading + text/target access
│   ├── models.py              # TF-IDF pipelines
│   ├── modeling.py            # CV, metrics, token explanations, plots
│   ├── train.py               # benchmark -> refit -> persist
│   └── predict.py             # classify new messages
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd SmsSpamDetector
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --folds 10 --test-size 0.25
python -m src.predict --input data/sms_spam.csv --output results/predictions.csv
```

The prediction input must contain a `message` column. The output appends a
`predicted_label` column.

## Methodology

1. Load and validate the message/label frame.
2. Build TF-IDF features inside each model pipeline (unigrams + bigrams,
   English stop words, `min_df=2`, sublinear TF) so vectorisation is fit on
   training folds only.
3. Compare naive Bayes, logistic regression, and linear SVC with 5-fold
   stratified CV, selecting by spam F1.
4. Refit the winner on all training rows, evaluate once on the hold-out set,
   and report ROC AUC / average precision in addition to F1.
5. Extract the most spam-indicative tokens from the fitted vectoriser and
   model weights for interpretability.

## Outputs

- `results/metrics.json` — dataset stats, CV table, best model, test metrics.
- `results/models/best_model.joblib` — vectoriser + classifier bundle.
- `results/predictions_test.csv` — held-out messages, labels, predictions.
- `results/top_tokens.csv` — strongest spam and ham tokens.
- `results/figures/model_comparison.png`, `confusion_matrix.png`,
  `top_tokens.png`.

## Testing

```bash
python -m pytest
```

Tests cover dataset integrity, the three text pipelines, metric correctness,
and a 2-fold CV smoke run on a stratified sample.

## Limitations

The corpus is SMS-only, English, and relatively old; message styles differ
from modern chat and email. A production filter should add threshold tuning
for a target precision, drift monitoring, and adversarial/prompt-injection
resistance beyond bag-of-words features.
