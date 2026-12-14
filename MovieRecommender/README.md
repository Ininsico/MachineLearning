# Movie Recommender

A biased matrix-factorization recommender trained with SGD. The project
generates a reproducible user/movie rating matrix with latent genre
preferences, compares the factor model against a global-mean baseline, and
produces top-N recommendations for users who have not yet rated each movie.

## Dataset

Synthetic, deterministic: 300 users x 80 movies across 5 latent genres, ~65%
dense (15,659 ratings). Ratings combine user and movie biases, genre affinity,
and Gaussian noise, clipped to 1-5 stars. No real user data is used. See
[`data/README.md`](data/README.md).

## Results

Random 80/20 rating split (12,509 train / 3,150 test):

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| Global mean baseline | 1.040 | 0.891 | — |
| **Matrix factorization (12 factors, 20 epochs)** | **0.717** | **0.578** | **0.524** |

The factor model cuts RMSE by **0.32** (about 31%) over the baseline by
learning user taste and movie genre structure, even though it never sees the
genre label.

## Project structure

```
MovieRecommender/
├── src/
│   ├── config.py
│   ├── data.py                # reproducible rating generator
│   ├── model.py               # biased matrix factorization (SGD)
│   ├── modeling.py            # rating metrics + plots
│   ├── train.py               # fit, evaluate, top-N recommendations
│   └── predict.py             # score user/movie pairs
├── tests/test_pipeline.py
├── pytest.ini
├── requirements.txt
└── results/                   # generated, gitignored
```

## Quickstart

```bash
cd MovieRecommender
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.train
python -m pytest
```

## Usage

```bash
python -m src.train --factors 16 --epochs 30 --top-k 10
python -m src.predict --input pairs.csv
```

The prediction input must contain `user_id` and `movie_id`; the output adds a
`predicted_rating` column in the 1-5 range. Unseen users or movies fall back to
the learned global mean.

## Methodology

1. Generate the rating matrix from latent genre preferences and biases.
2. Split ratings randomly 80/20; the test interactions are never used in
   training.
3. Fit a baseline that predicts the training mean for every pair.
4. Fit biased matrix factorization:
   `r_hat = mu + b_u + b_i + p_u · q_i` via SGD with L2 regularisation,
   clipping predictions to 1-5.
5. Evaluate both models with RMSE, MAE, and R2; log the per-epoch training
   RMSE curve.
6. Score all unrated movies for the first 10 users and write the top-N
   recommendation table.

## Outputs

- `results/metrics.json` — split stats, baseline and factor-model metrics,
  training history.
- `results/models/recommender.joblib` — fitted factor model + column contract.
- `results/predictions_test.csv` — held-out ratings vs predictions.
- `results/recommendations.csv` — top-10 movies for the first 10 users.
- `results/figures/training_curve.png`, `predictions_vs_actual.png`.

## Testing

```bash
python -m pytest
```

Three tests cover deterministic data generation, matrix-factorization
convergence and prediction bounds, and metric correctness.

## Limitations

The data is synthetic, so the learned factors recover the generator's latent
structure more cleanly than a real catalogue allows. The model is trained on
explicit ratings only (no implicit feedback), has no cold-start features, and
uses a fixed SGD schedule rather than early stopping. For production, add
negative sampling, ranking metrics (precision@k, NDCG), and per-user
evaluation.
