"""Synthetic transaction generator for Credit Card Fraud Detection."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "transactions.csv"
TARGET = "is_fraud"
FEATURE_COLUMNS = [
    "amount",
    "hour",
    "distance_from_home_km",
    "transactions_last_24h",
    "foreign_transaction",
    "card_present",
    "account_age_days",
]


def load_raw(path=None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)

    rng = np.random.default_rng(42)
    n_rows = 20000

    risk = rng.normal(0.0, 1.0, n_rows)
    fraud = rng.random(n_rows) < 0.025
    night = rng.random(n_rows) < np.where(fraud, 0.35, 0.08)

    amount = np.exp(
        3.9
        + 0.35 * risk
        + np.where(fraud, 0.8, 0.0)
        + rng.normal(0.0, 0.8, n_rows)
    )
    hour = np.where(
        night,
        rng.integers(0, 6, n_rows),
        rng.integers(6, 23, n_rows),
    )
    distance = np.exp(
        2.2
        + 0.30 * risk
        + np.where(fraud, 1.1, 0.0)
        + rng.normal(0.0, 0.9, n_rows)
    )
    transactions = np.maximum(
        0,
        rng.poisson(np.where(fraud, 4.5, 2.0) + np.abs(risk)),
    )
    foreign = rng.random(n_rows) < np.where(fraud, 0.22, 0.05)
    card_present = rng.random(n_rows) < np.where(fraud, 0.45, 0.80)
    account_age = np.clip(
        rng.normal(1400.0 - 300.0 * risk - np.where(fraud, 600.0, 0.0), 700.0),
        0,
        6000,
    ).astype(int)

    frame = pd.DataFrame(
        {
            "amount": amount.round(2),
            "hour": hour,
            "distance_from_home_km": distance.round(1),
            "transactions_last_24h": transactions,
            "foreign_transaction": foreign.astype(int),
            "card_present": card_present.astype(int),
            "account_age_days": account_age,
        }
    )
    frame[TARGET] = fraud.astype(int)
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
