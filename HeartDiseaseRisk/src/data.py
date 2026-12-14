"""Dataset loading and feature preparation for Heart Disease Risk."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"
TARGET = "heart_disease"
COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
FEATURE_COLUMNS = COLUMNS[:-1]


def load_raw(path=None) -> pd.DataFrame:
    frame = pd.read_csv(
        Path(path) if path else DATA_PATH,
        header=None,
        names=COLUMNS,
        na_values="?",
    )
    frame = frame.dropna(subset=["ca", "thal"]).reset_index(drop=True)
    frame[TARGET] = (frame["num"] > 0).astype(int)
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
