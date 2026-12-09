import pandas as pd 
import pytest
import tellco_analytics.features.store as feature_store

from tellco_analytics.features import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_satisfaction_proxy,
    validate_feature_data,
)


def test_load_customer_features():
    df = load_customer_features()

    assert df.shape == (106856, 33)
    assert "MSISDN/Number" in df.columns


def test_load_experience_features():
    df = load_experience_features()

    assert df.shape == (106856, 12)
    assert "MSISDN/Number" in df.columns


def test_load_experience_segments():
    df = load_experience_segments()

    assert df.shape == (88312, 2)
    assert "MSISDN/Number" in df.columns


def test_load_satisfaction_proxy():
    df = load_satisfaction_proxy()

    assert df.shape == (88312, 10)
    assert "MSISDN/Number" in df.columns


def test_validate_feature_data_success():
    df = load_customer_features().head(5)

    assert validate_feature_data(df) is True


def test_validate_feature_data_detects_duplicates():
    df = load_customer_features().head(5).copy()

    df = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(
        ValueError,
        match="Duplicate customer IDs detected."
    ):
        validate_feature_data(df)


def test_validate_feature_data_detects_missing_ids():
    df = load_customer_features().head(5).copy()

    df.loc[df.index[0], "MSISDN/Number"] = None

    with pytest.raises(
        ValueError,
        match="Customer IDs contain missing values."
    ):
        validate_feature_data(df)


def test_validate_feature_data_detects_missing_column():
    df = load_customer_features().head(5)

    df = df.drop(columns=["MSISDN/Number"])

    with pytest.raises(
        ValueError,
        match="Missing customer ID column"
    ):
        validate_feature_data(df)

def test_missing_feature_file_raises_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        feature_store,
        "FEATURES_DIR",
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="Feature file not found"
    ):
        feature_store.load_customer_features()