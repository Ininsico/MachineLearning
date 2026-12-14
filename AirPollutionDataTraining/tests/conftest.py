import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_df() -> pd.DataFrame:
    """A small, self-contained dataset with the same schema as production."""
    rng = np.random.default_rng(0)
    n_rows = 240
    dates = pd.date_range("2022-01-01", periods=n_rows, freq="D")

    pm25 = rng.uniform(10.0, 300.0, n_rows)
    pm10 = pm25 * rng.uniform(1.2, 2.5, n_rows)

    frame = pd.DataFrame(
        {
            "Date": dates.day,
            "Month": dates.month,
            "Year": dates.year,
            "Days": dates.dayofweek + 1,
            "Holidays_Count": rng.integers(0, 2, n_rows),
            "PM2.5": pm25,
            "PM10": pm10,
            "NO2": rng.uniform(5.0, 200.0, n_rows),
            "SO2": rng.uniform(1.0, 50.0, n_rows),
            "CO": rng.uniform(0.2, 3.0, n_rows),
            "Ozone": rng.uniform(5.0, 90.0, n_rows),
        }
    )
    frame["AQI"] = (
        0.55 * frame["PM10"]
        + 0.45 * frame["PM2.5"]
        + 0.8 * frame["NO2"]
        + 1.0 * frame["CO"]
        + 0.2 * frame["Ozone"]
    ).round().clip(10, 500).astype(int)
    return frame
