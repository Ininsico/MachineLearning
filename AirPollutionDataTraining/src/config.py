"""Project-wide paths and modelling constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DATA_PATH = DATA_DIR / "final_dataset.csv"
MODEL_DIR = RESULTS_DIR / "models"
FIGURE_DIR = RESULTS_DIR / "figures"

TARGET_COLUMN = "AQI"
POLLUTANT_COLUMNS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"]
REQUIRED_COLUMNS = [
    "Date",
    "Month",
    "Year",
    "Days",
    "Holidays_Count",
    *POLLUTANT_COLUMNS,
    TARGET_COLUMN,
]

DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42
DEFAULT_CV_FOLDS = 5
