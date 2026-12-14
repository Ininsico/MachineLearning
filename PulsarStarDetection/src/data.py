"""Dataset loading and feature preparation for Pulsar Star Detection."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "pulsar.csv"
TARGET = "pulsar"
FEATURE_COLUMNS = [
    "mean_ip",
    "std_ip",
    "kurtosis_ip",
    "skewness_ip",
    "mean_dm",
    "std_dm",
    "kurtosis_dm",
    "skewness_dm",
]


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(Path(path) if path else DATA_PATH)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
