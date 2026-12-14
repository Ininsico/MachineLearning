"""Dataset loading, validation, and train/test splitting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_SEED, DEFAULT_TEST_SIZE, POLLUTANT_COLUMNS, REQUIRED_COLUMNS


def _calendar_dates(df: pd.DataFrame) -> pd.Series:
    parts = df[["Year", "Month", "Date"]].rename(
        columns={"Year": "year", "Month": "month", "Date": "day"}
    )
    return pd.to_datetime(parts, errors="coerce")


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Raise a descriptive error if the raw frame does not match the schema."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    null_counts = df[REQUIRED_COLUMNS].isna().sum()
    if (null_counts > 0).any():
        columns = ", ".join(null_counts[null_counts > 0].index)
        raise ValueError(f"Dataset contains missing values in: {columns}")

    if not df["Month"].between(1, 12).all():
        raise ValueError("Month values must be in the range 1-12")
    if not df["Days"].between(1, 7).all():
        raise ValueError("Days values must be in the range 1-7 (ISO weekday)")
    if not df["Holidays_Count"].isin([0, 1]).all():
        raise ValueError("Holidays_Count must be 0 or 1")

    dates = _calendar_dates(df)
    if dates.isna().any():
        invalid = int(dates.isna().sum())
        raise ValueError(f"{invalid} rows contain invalid Year/Month/Date combinations")
    if dates.duplicated().any():
        duplicates = int(dates.duplicated().sum())
        raise ValueError(f"{duplicates} duplicate calendar dates found")

    numeric = df[[*POLLUTANT_COLUMNS, "AQI"]]
    if (numeric < 0).any().any():
        columns = ", ".join(numeric.columns[(numeric < 0).any()])
        raise ValueError(f"Negative concentrations/AQI found in: {columns}")

    return df


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    from .config import DEFAULT_DATA_PATH

    data_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    frame = pd.read_csv(data_path)
    validate_dataset(frame)
    return frame


def attach_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add a proper datetime column and sort chronologically."""
    ordered = df.copy()
    ordered["observed_on"] = _calendar_dates(df)
    return ordered.sort_values("observed_on").reset_index(drop=True)


def split_dataset(
    df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    strategy: str = "random",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train/test frames, either randomly or chronologically."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    if len(df) < 3:
        raise ValueError("At least 3 rows are required for a train/test split")

    if strategy == "random":
        train, test = train_test_split(df, test_size=test_size, random_state=seed)
        return train.copy(), test.copy()

    if strategy == "temporal":
        if "observed_on" not in df.columns:
            raise ValueError("Temporal splitting requires an 'observed_on' column")
        ordered = df.sort_values("observed_on").reset_index(drop=True)
        n_test = max(1, int(round(len(ordered) * test_size)))
        n_train = len(ordered) - n_test
        if n_train < 1:
            raise ValueError("test_size leaves no training rows")
        return ordered.iloc[:n_train].copy(), ordered.iloc[n_train:].copy()

    raise ValueError(f"Unknown split strategy: {strategy!r} (use 'random' or 'temporal')")
