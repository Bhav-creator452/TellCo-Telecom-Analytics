
import pandas as pd
import pytest

import tellco_analytics.features.store as feature_store

from tellco_analytics.features import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_engagement_segments,
    load_satisfaction_proxy,
    load_satisfaction_composite,
    load_engagement_experience_scores,
    load_satisfaction_segments,
    validate_feature_data,
)


# Existing feature loaders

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


# New feature loaders

def test_load_engagement_segments():
    df = load_engagement_segments()

    assert df.shape == (106856, 3)
    assert "MSISDN/Number" in df.columns
    assert "engagement_cluster" in df.columns
    assert "engagement_segment" in df.columns

    assert df["MSISDN/Number"].nunique() == 106856
    assert df["engagement_segment"].notna().all()

    assert set(df["engagement_segment"].unique()) == {
        "Low",
        "Medium",
        "High",
    }


def test_load_satisfaction_composite():
    df = load_satisfaction_composite()

    assert df.shape == (88312, 4)
    assert "satisfaction_score" in df.columns


def test_load_engagement_experience_scores():
    df = load_engagement_experience_scores()

    assert df.shape == (88312, 5)
    assert "engagement_score" in df.columns
    assert "experience_score" in df.columns


def test_load_satisfaction_segments():
    df = load_satisfaction_segments()

    assert df.shape == (88312, 6)
    assert "satisfaction_segment" in df.columns


# Feature data validation tests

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


def test_validate_feature_data_detects_empty_dataframe():
    df = pd.DataFrame(columns=["MSISDN/Number"])

    with pytest.raises(
        ValueError,
        match="Feature DataFrame is empty."
    ):
        validate_feature_data(df)


# Missing-file handling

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
