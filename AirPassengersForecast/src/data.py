"""Dataset loading and lag-feature construction for airline passengers."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "airline-passengers.csv"
TARGET = "Passengers"
FEATURE_COLUMNS = [
    "trend",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_12",
]


def load_raw(path=None) -> pd.DataFrame:
    frame = pd.read_csv(Path(path) if path else DATA_PATH)
    frame["Month"] = pd.to_datetime(frame["Month"])
    return frame.sort_values("Month").reset_index(drop=True)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    series = frame[TARGET].astype(float)
    features = pd.DataFrame(index=frame.index)
    features["trend"] = np.arange(len(frame), dtype=float)

    month_angle = 2.0 * np.pi * (frame["Month"].dt.month.astype(float) - 1.0) / 12.0
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)

    features["lag_1"] = series.shift(1)
    features["lag_2"] = series.shift(2)
    features["lag_12"] = series.shift(12)
    features["rolling_mean_3"] = series.shift(1).rolling(3).mean()
    features["rolling_mean_12"] = series.shift(1).rolling(12).mean()
    return features


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(float)


def build_supervised(frame: pd.DataFrame):
    """Return aligned features, target, and source rows (lags dropped)."""
    features = build_features(frame)
    target = get_target(frame)
    mask = features.notna().all(axis=1) & target.notna()
    X = features[mask].reset_index(drop=True)
    y = target[mask].reset_index(drop=True)
    aligned = frame.loc[mask].reset_index(drop=True)
    return X, y, aligned
