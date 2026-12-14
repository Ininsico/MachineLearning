# Space Exploration - Hazardous NEO Prediction

Predict whether a near-Earth object (NEO) is hazardous from physical and
orbital-approach features. The project trains a PyTorch MLP and two sklearn
baselines, tunes decision thresholds on a validation split, and saves the best
model for inference.

## Dataset

`data/neo.csv` - a near-Earth-object catalogue export with CNEOS-style fields.
The 9 MB file is gitignored; place it in `data/neo.csv` before training.

| Column | Meaning |
|---|---|
| `id`, `name` | object identifiers |
| `est_diameter_min`, `est_diameter_max` | estimated diameter range (km) |
| `relative_velocity` | approach velocity |
| `miss_distance` | closest approach distance |
| `absolute_magnitude` | intrinsic brightness proxy |
| `orbiting_body` | body the object orbits (categorical) |
| `sentry_object` | Sentry monitoring flag (boolean) |
| `hazardous` | target label (boolean) |

## Preprocessing

1. Engineer `est_diameter_mean` and `est_diameter_span` from the diameter range.
2. Convert `sentry_object` to integers and label-encode `orbiting_body`, fitting
   encoders on the training split only.
3. Standardise numeric and engineered features with statistics from training.
4. Stratified 80/10/10 train/validation/test split with a fixed seed.

## Models

| Model | Details |
|---|---|
| PyTorch MLP | 128 -> 64 -> 32 hidden layers, BatchNorm, ReLU, dropout 0.3, BCE-with-logits with `pos_weight` for class imbalance; Adam + ReduceLROnPlateau; best validation checkpoint retained. |
| Logistic regression | Balanced class weights, max_iter 1000. |
| Random forest | 200 trees, balanced class weights. |

Probability thresholds are tuned on the validation set to maximise F1, then
applied once to the test set. The best model by test ROC-AUC is saved as
`models/best_model.joblib` (sklearn) or `models/best_model.pt` (PyTorch).
Feature importances from the random forest are exported as well.

## Project structure

```
spaceexploration/
├── data/neo.csv               # input catalogue (gitignored)
├── models/                    # trained models and figures (gitignored)
├── src/
│   ├── config.py              # paths, columns, hyper-parameters, device
│   ├── data.py                # loading, feature engineering, splits
│   ├── models.py              # PyTorch MLP definition
│   ├── train.py               # torch training loop + inference
│   └── evaluate.py            # metrics, threshold tuning, plots
├── train.py                   # full experiment entry point
└── predict.py                 # batch / single-row inference
```

## Usage

Train all models and write artifacts:

```bash
cd spaceexploration
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python train.py
```

Run prints device selection, split sizes, the positive rate, per-model
thresholds, accuracy/precision/recall/F1/ROC-AUC, a classification report, a
confusion matrix, a ROC plot, and a final summary. PyTorch uses CUDA when
available and falls back to CPU.

Predict from a CSV:

```bash
python predict.py data/neo.csv
```

Predict a single object from explicit fields:

```bash
python predict.py --est_diameter_min 0.3 --est_diameter_max 0.7 \
  --relative_velocity 60000 --miss_distance 4000000 \
  --absolute_magnitude 19 --orbiting_body Earth --sentry_object False
```

The output includes `hazardous_probability` and `predicted_hazardous`
(threshold 0.5).

## Outputs

- `models/best_model.joblib` or `models/best_model.pt` - best model for inference.
- `models/roc_curve.png`, `models/train_history.png` - evaluation figures.
- `models/feature_importance.csv` - random-forest importances.
- `models/neo_mlp.pt` - latest MLP checkpoint.

All model artifacts are gitignored.

## Notes and limitations

- The catalogue is a static snapshot with no observation dates, so temporal
  drift and leakage-by-time cannot be evaluated.
- Hazard labels are imbalanced; accuracy alone is misleading, which is why the
  README and training output report precision, recall, F1, and ROC-AUC.
- Threshold tuning uses a small validation split; results can shift with a
  different seed.
- There is no automated test suite in this project.
