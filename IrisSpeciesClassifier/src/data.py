"""Dataset loading and feature preparation for Iris Species Classifier."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "iris.csv"
TARGET = "species"
FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = load_iris(as_frame=True)
    frame = dataset.frame.rename(columns={"target": TARGET}).copy()
    frame[TARGET] = frame[TARGET].map(dict(enumerate(dataset.target_names)))
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)
