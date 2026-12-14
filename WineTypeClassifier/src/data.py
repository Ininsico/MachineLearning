"""Dataset loading and feature preparation for Wine Type Classifier."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "wine.csv"
TARGET = "wine_type"
FEATURE_COLUMNS = list(load_wine(as_frame=True).feature_names)


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = load_wine(as_frame=True)
    frame = dataset.frame.rename(columns={"target": TARGET}).copy()
    frame[TARGET] = frame[TARGET].map(dict(enumerate(dataset.target_names)))
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)
