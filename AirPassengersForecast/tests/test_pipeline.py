import pytest

from src.data import build_supervised, load_raw
from src.modeling import regression_metrics, time_series_cv
from src.models import build_models


def test_dataset_loads_in_chronological_order():
    frame = load_raw()
    assert len(frame) == 144
    assert frame["Month"].is_monotonic_increasing


def test_lag_features_line_up_with_the_series():
    X, y, aligned = build_supervised(load_raw())
    assert len(X) == len(y) == len(aligned) == 132
    assert X["lag_1"].iloc[0] == pytest.approx(118.0)
    assert X["lag_12"].iloc[0] == pytest.approx(112.0)
    assert X.notna().all().all()


def test_load_raw_parses_month_column_from_path(tmp_path):
    frame = load_raw()
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)
    loaded = load_raw(path)
    assert str(loaded["Month"].dtype).startswith("datetime64")


def test_metrics_perfect_forecast():
    metrics = regression_metrics([100, 110, 120], [100, 110, 120])
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["r2"] == 1.0


def test_time_series_cv_smoke():
    X, y, _ = build_supervised(load_raw())
    results = time_series_cv(
        build_models(seed=0), X.iloc[:80], y.iloc[:80], splits=2
    )
    assert len(results) == 3
    assert results["rank"].tolist() == [1, 2, 3]
