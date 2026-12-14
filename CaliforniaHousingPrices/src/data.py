"""Dataset loading and feature preparation for California Housing Prices."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "california_housing.csv"
TARGET = "median_house_value"
RAW_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
FEATURE_COLUMNS = [*RAW_FEATURES, "rooms_per_person", "bedrooms_ratio"]


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = fetch_california_housing(as_frame=True)
    frame = dataset.frame.rename(columns={"MedHouseVal": TARGET}).copy()
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[RAW_FEATURES].astype(float).copy()
    features["rooms_per_person"] = features["AveRooms"] / features["AveOccup"].clip(
        lower=1.0
    )
    features["bedrooms_ratio"] = features["AveBedrms"] / features["AveRooms"].clip(
        lower=1e-6
    )
    return features[FEATURE_COLUMNS]


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(float)
