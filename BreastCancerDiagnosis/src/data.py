"""Dataset loading and feature preparation for Breast Cancer Diagnosis."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "breast_cancer.csv"
TARGET = "diagnosis"
FEATURE_COLUMNS = list(load_breast_cancer(as_frame=True).feature_names)


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    dataset = load_breast_cancer(as_frame=True)
    frame = dataset.frame.rename(columns={"target": TARGET}).copy()
    frame[TARGET] = frame[TARGET].map({0: "malignant", 1: "benign"})
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)
