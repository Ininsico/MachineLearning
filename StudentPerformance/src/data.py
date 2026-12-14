"""Dataset loading and feature preparation for Student Performance."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student-por.csv"
TARGET = "G3"
NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]
CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(Path(path) if path else DATA_PATH)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[NUMERIC_FEATURES].astype(float).copy()
    dummies = pd.get_dummies(
        frame[CATEGORICAL_FEATURES], drop_first=True, dtype=float
    )
    return pd.concat([features, dummies], axis=1)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(float)
