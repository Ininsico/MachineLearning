"""Dataset loading and feature preparation for Digits Recognizer."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_digits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "digits.csv"
TARGET = "digit"
FEATURE_COLUMNS = [f"pixel_{row}_{col}" for row in range(8) for col in range(8)]


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = load_digits(as_frame=True)
    frame = dataset.frame.rename(columns={"target": TARGET}).copy()
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
