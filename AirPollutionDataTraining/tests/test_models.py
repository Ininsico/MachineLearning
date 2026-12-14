import joblib
import pytest
from sklearn.base import clone

from src.evaluation import cross_validate_models, regression_metrics
from src.features import build_features, get_target
from src.models import build_model_zoo


def test_regression_metrics_perfect_predictions():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)


def test_regression_metrics_known_values():
    metrics = regression_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])
    assert metrics["rmse"] == pytest.approx((2.0 / 3.0) ** 0.5)
    assert metrics["mae"] == pytest.approx(2.0 / 3.0)
    assert metrics["r2"] == pytest.approx(0.0)


def test_model_zoo_contains_all_candidates():
    zoo = build_model_zoo(seed=0)
    assert set(zoo) == {
        "linear_regression",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
    }


def test_model_zoo_subset_selection():
    zoo = build_model_zoo(seed=0, names=["ridge", "xgboost"])
    assert list(zoo) == ["ridge", "xgboost"]


def test_model_zoo_rejects_unknown_name():
    with pytest.raises(ValueError, match="nope"):
        build_model_zoo(names=["nope"])


def test_cross_validation_returns_ranked_table(synthetic_df):
    features = build_features(synthetic_df)
    target = get_target(synthetic_df)
    results = cross_validate_models(
        build_model_zoo(seed=0, names=["linear_regression", "ridge"]),
        features,
        target,
        folds=3,
        seed=0,
    )
    assert list(results["rank"]) == [1, 2]
    assert results["cv_rmse_mean"].is_monotonic_increasing
    assert (results["cv_r2_mean"] <= 1.0).all()


def test_bundle_round_trip(synthetic_df, tmp_path):
    features = build_features(synthetic_df)
    target = get_target(synthetic_df)
    model = build_model_zoo(seed=0)["linear_regression"]
    model.fit(features, target)

    bundle = {
        "model": model,
        "feature_columns": list(features.columns),
        "target": "AQI",
    }
    path = tmp_path / "bundle.joblib"
    joblib.dump(bundle, path)

    loaded = joblib.load(path)
    predictions = loaded["model"].predict(features)
    assert predictions.shape == (len(synthetic_df),)
    assert loaded["feature_columns"] == list(features.columns)


def test_models_are_independent_across_folds(synthetic_df):
    features = build_features(synthetic_df)
    target = get_target(synthetic_df)
    model = build_model_zoo(seed=0)["ridge"]
    first = clone(model).fit(features, target)
    second = clone(model).fit(features, target)
    assert first is not second
