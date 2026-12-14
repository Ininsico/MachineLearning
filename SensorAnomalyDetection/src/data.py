"""Synthetic multivariate IoT sensor stream with injected anomalies."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sensor_readings.csv"
TARGET = "is_anomaly"
FEATURE_COLUMNS = ["temperature_c", "pressure_kpa", "vibration_mm_s"]


def load_raw(path=None) -> pd.DataFrame:
    """Generate a reproducible 5,000-reading stream with ~3% anomalies."""
    if path is not None:
        return pd.read_csv(path)

    rng = np.random.default_rng(7)
    n_rows = 5000
    readings = np.column_stack(
        [
            rng.normal(70.0, 2.0, n_rows),
            rng.normal(100.0, 5.0, n_rows),
            rng.normal(0.5, 0.1, n_rows),
        ]
    )

    anomaly_mask = rng.random(n_rows) < 0.03
    n_anomalies = int(anomaly_mask.sum())
    readings[anomaly_mask, 0] += rng.normal(0.0, 8.0, n_anomalies)
    readings[anomaly_mask, 1] += rng.normal(0.0, 15.0, n_anomalies)
    readings[anomaly_mask, 2] += rng.choice([-1.0, 1.0], n_anomalies) * rng.uniform(
        0.3, 0.8, n_anomalies
    )

    frame = pd.DataFrame(readings, columns=FEATURE_COLUMNS)
    frame["timestamp"] = pd.date_range("2025-01-01", periods=n_rows, freq="h")
    frame[TARGET] = anomaly_mask.astype(int)
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[FEATURE_COLUMNS].astype(float)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(int)
