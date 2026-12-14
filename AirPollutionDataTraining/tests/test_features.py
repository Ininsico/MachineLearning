import numpy as np
import pytest

from src.features import FEATURE_COLUMNS, build_features, get_target


def test_build_features_returns_expected_columns(synthetic_df):
    features = build_features(synthetic_df)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == len(synthetic_df)


def test_build_features_has_no_missing_values(synthetic_df):
    features = build_features(synthetic_df)
    assert not features.isna().any().any()


def test_cyclical_encodings_are_bounded(synthetic_df):
    features = build_features(synthetic_df)
    for column in ("month_sin", "month_cos", "dow_sin", "dow_cos"):
        assert features[column].between(-1.0, 1.0).all()


def test_january_encoding_is_canonical(synthetic_df):
    features = build_features(synthetic_df)
    january = features[synthetic_df["Month"] == 1]
    assert np.allclose(january["month_sin"], 0.0)
    assert np.allclose(january["month_cos"], 1.0)


def test_weekend_flag_follows_iso_weekday(synthetic_df):
    features = build_features(synthetic_df)
    expected = (synthetic_df["Days"] >= 6).astype(float)
    assert (features["is_weekend"] == expected).all()


def test_pm_ratio_matches_definition(synthetic_df):
    features = build_features(synthetic_df)
    expected = synthetic_df["PM2.5"] / synthetic_df["PM10"].clip(lower=1e-6)
    assert np.allclose(features["pm25_pm10_ratio"], expected)


def test_build_features_flags_missing_source_columns(synthetic_df):
    broken = synthetic_df.drop(columns=["Ozone"])
    with pytest.raises(ValueError, match="Ozone"):
        build_features(broken)


def test_get_target(synthetic_df):
    target = get_target(synthetic_df)
    assert target.dtype == float
    assert np.allclose(target, synthetic_df["AQI"].astype(float))
