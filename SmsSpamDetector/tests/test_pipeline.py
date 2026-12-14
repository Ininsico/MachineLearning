from src.data import TARGET, get_target, get_text, load_raw
from src.modeling import cross_validate_models, evaluate_predictions
from src.models import build_models


def test_dataset_loads():
    frame = load_raw()
    assert len(frame) > 5000
    assert set(frame[TARGET]) == {"ham", "spam"}
    assert get_text(frame).str.len().gt(0).all()


def test_models_include_text_baselines():
    models = build_models(seed=0)
    assert {"naive_bayes", "logistic_regression", "linear_svc"} <= set(models)


def test_metrics_perfect_predictions():
    y = ["ham", "ham", "spam", "spam"]
    metrics = evaluate_predictions(y, y)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


def test_cross_validation_smoke():
    frame = load_raw().groupby(TARGET, group_keys=False).head(150)
    texts = get_text(frame)
    target = get_target(frame)
    models = build_models(seed=0)
    results = cross_validate_models(models, texts, target, folds=2, seed=0)
    assert len(results) == len(models)
    assert results["rank"].tolist() == list(range(1, len(models) + 1))
