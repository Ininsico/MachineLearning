"""Dataset loading and feature preparation for Palmer Penguins Classifier."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "penguins.csv"
TARGET = "species"
NUMERIC_FEATURES = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]


def load_raw(path=None) -> pd.DataFrame:
    frame = pd.read_csv(Path(path) if path else DATA_PATH)
    frame = frame.dropna(
        subset=[*NUMERIC_FEATURES, "sex", "species"]
    ).reset_index(drop=True)
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[NUMERIC_FEATURES].astype(float).copy()
    island = pd.get_dummies(frame["island"], prefix="island", dtype=float)
    sex = pd.get_dummies(frame["sex"], prefix="sex", dtype=float)
    return pd.concat([features, island, sex], axis=1)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)
