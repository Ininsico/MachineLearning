from src.data import build_features, get_target, load_raw
from src.modeling import cross_validate_models, regression_metrics
from src.models import build_models


def test_dataset_loads():
    frame = load_raw()
    assert len(frame) > 50
    assert get_target(frame).notna().all()


def test_features_are_numeric_and_complete():
    features = build_features(load_raw())
    assert not features.empty
    assert features.select_dtypes(include="number").shape[1] == features.shape[1]
    assert not features.isna().any().any()


def test_models_include_baselines():
    models = build_models(seed=0)
    assert {"linear_regression", "ridge", "random_forest"} <= set(models)


def test_metrics_perfect_predictions():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_cross_validation_smoke():
    frame = load_raw()
    sample = frame.sample(n=min(len(frame), 300), random_state=0)
    features = build_features(sample)
    target = get_target(sample)
    models = build_models(seed=0)
    results = cross_validate_models(models, features, target, folds=2, seed=0)
    assert len(results) == len(models)
    assert results["rank"].tolist() == list(range(1, len(models) + 1))
