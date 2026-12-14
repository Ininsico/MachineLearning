"""Dataset loading for SMS Spam Detection."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sms_spam.csv"
TARGET = "label"
TEXT_COLUMN = "message"


def load_raw(path=None) -> pd.DataFrame:
    return pd.read_csv(Path(path) if path else DATA_PATH)


def get_text(frame: pd.DataFrame) -> pd.Series:
    return frame[TEXT_COLUMN].astype(str)


def get_target(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)
