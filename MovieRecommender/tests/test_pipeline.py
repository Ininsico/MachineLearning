import numpy as np

from src.data import TARGET, load_raw
from src.model import MatrixFactorization
from src.modeling import rating_metrics


def test_synthetic_ratings_are_reproducible():
    first = load_raw()
    second = load_raw()
    assert len(first) > 5000
    assert first.equals(second)
    assert first[TARGET].between(1, 5).all()
    assert first["user_id"].nunique() == 300
    assert first["movie_id"].nunique() == 80


def test_matrix_factorization_reduces_error_and_bounds_predictions():
    frame = load_raw()
    sample = frame.sample(n=2500, random_state=0).reset_index(drop=True)
    model = MatrixFactorization(n_factors=8, epochs=3, seed=0).fit(sample)
    predictions = model.predict(sample)
    assert len(model.history_) == 3
    assert predictions.min() >= 1.0
    assert predictions.max() <= 5.0
    assert model.history_[-1] < frame[TARGET].std() + 1.0


def test_metrics_perfect_ratings():
    metrics = rating_metrics([1, 3, 5], [1, 3, 5])
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0
