"""Feature engineering for the AQI regression task."""

import numpy as np
import pandas as pd

from .config import POLLUTANT_COLUMNS, TARGET_COLUMN

FEATURE_COLUMNS = [
    *POLLUTANT_COLUMNS,
    "holiday",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "pm25_pm10_ratio",
]

_REQUIRED_SOURCE_COLUMNS = [*POLLUTANT_COLUMNS, "Holidays_Count", "Month", "Days"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw daily rows into a model-ready feature frame.

    The transformation is row-wise and stateless, so it can be applied
    identically to training data and to new batches at prediction time.
    """
    missing = [column for column in _REQUIRED_SOURCE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing columns required for feature engineering: " + ", ".join(missing)
        )

    features = pd.DataFrame(index=df.index)
    for column in POLLUTANT_COLUMNS:
        features[column] = df[column].astype(float)

    features["holiday"] = df["Holidays_Count"].astype(float)

    month_angle = 2.0 * np.pi * (df["Month"].astype(float) - 1.0) / 12.0
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)

    weekday_angle = 2.0 * np.pi * (df["Days"].astype(float) - 1.0) / 7.0
    features["dow_sin"] = np.sin(weekday_angle)
    features["dow_cos"] = np.cos(weekday_angle)
    features["is_weekend"] = (df["Days"] >= 6).astype(float)

    features["pm25_pm10_ratio"] = df["PM2.5"].astype(float) / df["PM10"].astype(float).clip(lower=1e-6)

    return features[FEATURE_COLUMNS]


def get_target(df: pd.DataFrame) -> pd.Series:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column {TARGET_COLUMN!r} is not present")
    return df[TARGET_COLUMN].astype(float)
