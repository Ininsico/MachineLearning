from src.data import TARGET, build_features, get_target, load_raw
from src.modeling import cross_validate_models, evaluate_predictions
from src.models import build_models


def test_dataset_loads():
    frame = load_raw()
    assert len(frame) > 50
    assert TARGET in frame.columns
    assert get_target(frame).notna().all()


def test_features_are_numeric_and_complete():
    features = build_features(load_raw())
    assert not features.empty
    assert features.select_dtypes(include="number").shape[1] == features.shape[1]
    assert not features.isna().any().any()


def test_models_include_baselines():
    models = build_models(seed=0)
    assert {"logistic_regression", "random_forest", "hist_gradient_boosting"} <= set(
        models
    )


def test_metrics_perfect_predictions():
    y = [0, 0, 1, 1]
    metrics = evaluate_predictions(y, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0


def test_cross_validation_smoke():
    frame = load_raw().groupby(TARGET, group_keys=False).head(30)
    features = build_features(frame)
    target = get_target(frame)
    models = build_models(seed=0)
    results = cross_validate_models(models, features, target, folds=2, seed=0)
    assert len(results) == len(models)
    assert results["rank"].tolist() == list(range(1, len(models) + 1))
