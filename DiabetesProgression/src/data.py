"""Dataset loading and feature preparation for Diabetes Progression."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_diabetes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
TARGET = "progression"
FEATURE_COLUMNS = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = load_diabetes(as_frame=True)
    frame = dataset.frame.rename(columns={"target": TARGET}).copy()
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(float)
