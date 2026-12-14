import numpy as np

from src.data import FEATURE_COLUMNS, build_features, get_target, load_raw
from src.model import build_detector
from src.modeling import anomaly_scores, evaluate_anomalies


def test_synthetic_stream_is_reproducible():
    first = load_raw()
    second = load_raw()
    assert len(first) == 5000
    assert set(FEATURE_COLUMNS) <= set(first.columns)
    assert first.equals(second)


def test_injected_anomaly_rate_is_about_three_percent():
    labels = get_target(load_raw())
    assert 0.02 <= labels.mean() <= 0.04


def test_features_are_numeric_and_complete():
    features = build_features(load_raw())
    assert features.shape[1] == len(FEATURE_COLUMNS)
    assert not features.isna().any().any()


def test_detector_scores_are_shaped_correctly():
    frame = load_raw().head(500)
    features = build_features(frame)
    detector = build_detector(seed=0, contamination=0.05).fit(features)
    scores = anomaly_scores(detector, features)
    predictions = (detector.predict(features) == -1).astype(int)
    assert scores.shape == (len(frame),)
    assert np.isfinite(scores).all()
    assert predictions.sum() > 0


def test_perfect_detection_metrics():
    y = [0, 0, 1, 1]
    metrics = evaluate_anomalies(y, y, [0.1, 0.2, 0.8, 0.9])
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
