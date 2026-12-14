import pandas as pd
import pytest

from src.data import attach_date_index, load_dataset, split_dataset, validate_dataset


def test_validate_dataset_accepts_valid_frame(synthetic_df):
    returned = validate_dataset(synthetic_df)
    assert returned is synthetic_df


def test_validate_dataset_flags_missing_columns(synthetic_df):
    broken = synthetic_df.drop(columns=["PM10"])
    with pytest.raises(ValueError, match="PM10"):
        validate_dataset(broken)


def test_validate_dataset_flags_missing_values(synthetic_df):
    broken = synthetic_df.copy()
    broken.loc[3, "NO2"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(broken)


def test_validate_dataset_flags_invalid_dates(synthetic_df):
    broken = synthetic_df.copy()
    broken.loc[0, "Month"] = 2
    broken.loc[0, "Date"] = 30
    with pytest.raises(ValueError, match="invalid Year/Month/Date"):
        validate_dataset(broken)


def test_validate_dataset_flags_duplicate_dates(synthetic_df):
    broken = pd.concat([synthetic_df, synthetic_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate calendar dates"):
        validate_dataset(broken)


def test_load_dataset_round_trip(synthetic_df, tmp_path):
    path = tmp_path / "data.csv"
    synthetic_df.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert len(loaded) == len(synthetic_df)
    assert list(loaded.columns) == list(synthetic_df.columns)


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_attach_date_index_is_sorted(synthetic_df):
    shuffled = synthetic_df.sample(frac=1.0, random_state=1)
    indexed = attach_date_index(shuffled)
    assert indexed["observed_on"].is_monotonic_increasing
    assert indexed["observed_on"].dt.year.iloc[0] == 2022


def test_random_split_sizes(synthetic_df):
    train, test = split_dataset(synthetic_df, test_size=0.25, seed=0, strategy="random")
    assert len(train) + len(test) == len(synthetic_df)
    assert len(test) == pytest.approx(len(synthetic_df) * 0.25, abs=1)
    overlap = set(train.index) & set(test.index)
    assert not overlap


def test_temporal_split_holds_out_the_tail(synthetic_df):
    indexed = attach_date_index(synthetic_df)
    train, test = split_dataset(indexed, test_size=0.2, strategy="temporal")
    assert len(train) + len(test) == len(indexed)
    assert train["observed_on"].max() < test["observed_on"].min()
    assert len(test) == round(len(indexed) * 0.2)


def test_temporal_split_requires_date_index(synthetic_df):
    with pytest.raises(ValueError, match="observed_on"):
        split_dataset(synthetic_df, strategy="temporal")


def test_unknown_split_strategy_rejected(synthetic_df):
    with pytest.raises(ValueError, match="Unknown split strategy"):
        split_dataset(synthetic_df, strategy="bogus")
