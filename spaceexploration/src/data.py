"""Feature engineering, encoding, splitting and scaling for the NEO dataset.

``build_pipeline`` is the single entry point used by training: it derives two
diameter features, label-encodes the categorical columns, standardises the
numeric/engineered ones (fit on the training split only) and returns the
train/val/test splits together with the fitted scaler and feature order.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src import config


def load_raw(path=None):
    """Read the raw NEO CSV.

    Args:
        path: Optional CSV path; defaults to ``config.DATA_PATH``.

    Returns:
        The DataFrame exactly as stored on disk (no cleaning applied).
    """
    path = Path(path or config.DATA_PATH)
    df = pd.read_csv(path)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived diameter columns and cast the boolean flag to 0/1.

    Args:
        df: Raw NEO records containing the ``est_diameter_*`` and
            ``sentry_object`` columns.

    Returns:
        A copy of ``df`` with ``est_diameter_mean`` (average diameter),
        ``est_diameter_span`` (max - min) and an integer ``sentry_object``.
    """
    df = df.copy()
    df["est_diameter_mean"] = (df["est_diameter_min"] + df["est_diameter_max"]) / 2.0
    df["est_diameter_span"] = df["est_diameter_max"] - df["est_diameter_min"]
    df["sentry_object"] = df["sentry_object"].astype(int)
    return df


def encode_categoricals(X_train, X_val, X_test, cat_cols):
    """Label-encode the categorical columns in place using encoders fit on the training split.

    Args:
        X_train: Training features (mutated: categorical columns become integers).
        X_val: Validation features (mutated, transformed with the train encoders).
        X_test: Test features (mutated, transformed with the train encoders).
        cat_cols: Names of the categorical columns to encode.

    Returns:
        Tuple ``(X_train, X_val, X_test, encoders)`` where ``encoders`` maps a
        column name to its fitted ``LabelEncoder``.

    Raises:
        ValueError: If validation/test data contain a category never seen in
            training, since ``LabelEncoder`` cannot map it.
    """
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(X_train[col].astype(str))
        encoders[col] = le
        X_train[col] = le.transform(X_train[col].astype(str))
        X_val[col] = le.transform(X_val[col].astype(str))
        X_test[col] = le.transform(X_test[col].astype(str))
    return X_train, X_val, X_test, encoders


def build_pipeline(df: pd.DataFrame):
    """Turn raw NEO records into scaled, encoded train/val/test splits.

    Two splits are taken: ``TEST_SIZE`` of the rows are held out first, then
    ``VAL_SIZE`` of the remainder becomes validation. Both splits are stratified
    on the target so the rare hazardous class keeps its proportion.

    Args:
        df: Raw records as returned by ``load_raw``.

    Returns:
        Dict with ``X_train``/``X_val``/``X_test`` DataFrames (feature column
        order preserved), the matching ``y_*`` arrays, the fitted ``scaler`` and
        ``feature_names``.
    """
    df = engineer_features(df)
    feature_cols = config.NUMERIC_COLS + config.CAT_COLS + config.ENGINEERED_COLS

    X = df[feature_cols].copy()
    y = df[config.TARGET_COL].astype(int).values

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=config.VAL_SIZE, stratify=y_trainval, random_state=config.RANDOM_SEED,
    )

    scaler = StandardScaler()
    X_train, X_val, X_test, _ = encode_categoricals(
        X_train, X_val, X_test, config.CAT_COLS
    )
    X_train[config.NUMERIC_COLS + config.ENGINEERED_COLS] = scaler.fit_transform(
        X_train[config.NUMERIC_COLS + config.ENGINEERED_COLS]
    )
    X_val[config.NUMERIC_COLS + config.ENGINEERED_COLS] = scaler.transform(
        X_val[config.NUMERIC_COLS + config.ENGINEERED_COLS]
    )
    X_test[config.NUMERIC_COLS + config.ENGINEERED_COLS] = scaler.transform(
        X_test[config.NUMERIC_COLS + config.ENGINEERED_COLS]
    )

    feature_names = list(X_train.columns)
    splits = {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "scaler": scaler, "feature_names": feature_names,
    }
    return splits


def get_pos_weight(y):
    """Return the ``neg/pos`` ratio used to weight the hazardous class in the BCE loss.

    Args:
        y: Binary label array or Series.

    Returns:
        Float weight; the positive count is floored at 1 to avoid division by
        zero on an all-negative split.
    """
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    # weight = neg / pos, standard for BCEWithLogits
    return neg / max(pos, 1)
