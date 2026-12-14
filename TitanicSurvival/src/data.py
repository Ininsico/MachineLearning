"""Dataset loading and feature preparation for Titanic Survival."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "titanic.csv"
TARGET = "Survived"
FEATURE_COLUMNS = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "family_size",
    "is_alone",
    "embarked_C",
    "embarked_Q",
    "embarked_S",
]


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(Path(path) if path else DATA_PATH)


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=frame.index)
    features["pclass"] = frame["Pclass"].astype(float)
    features["sex"] = frame["Sex"].map({"male": 0.0, "female": 1.0}).astype(float)
    features["age"] = frame["Age"].astype(float).fillna(29.7)
    features["sibsp"] = frame["SibSp"].astype(float)
    features["parch"] = frame["Parch"].astype(float)
    features["fare"] = frame["Fare"].astype(float).fillna(32.2)
    family_size = frame["SibSp"].astype(float) + frame["Parch"].astype(float) + 1.0
    features["family_size"] = family_size
    features["is_alone"] = (family_size == 1.0).astype(float)
    embarked = frame["Embarked"].fillna("S")
    for port in ("C", "Q", "S"):
        features[f"embarked_{port}"] = (embarked == port).astype(float)
    return features[FEATURE_COLUMNS]


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
