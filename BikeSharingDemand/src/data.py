"""Dataset loading and feature preparation for Bike Sharing Demand."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "day.csv"
TARGET = "cnt"
RAW_FEATURES = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]
FEATURE_COLUMNS = [
    *RAW_FEATURES,
    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos",
]


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(Path(path) if path else DATA_PATH)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[RAW_FEATURES].astype(float).copy()
    month_angle = 2.0 * np.pi * (frame["mnth"].astype(float) - 1.0) / 12.0
    features["month_sin"] = np.sin(month_angle)
    features["month_cos"] = np.cos(month_angle)
    weekday_angle = 2.0 * np.pi * frame["weekday"].astype(float) / 7.0
    features["weekday_sin"] = np.sin(weekday_angle)
    features["weekday_cos"] = np.cos(weekday_angle)
    return features[FEATURE_COLUMNS]


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(float)
