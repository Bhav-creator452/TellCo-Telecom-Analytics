import pandas as pd
import pytest

import tellco_analytics.features.store as feature_store


@pytest.fixture
def feature_data(tmp_path, monkeypatch):
    """Create temporary feature files for independent loader tests."""

    monkeypatch.setattr(feature_store, "FEATURES_DIR", tmp_path)

    datasets = {
        "customer_features.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "feature_1": [10, 20, 30],
        }),
        "customer_experience_features.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "experience_score": [40, 50, 60],
        }),
        "customer_experience_segments.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "experience_cluster": [0, 1, 2],
        }),
        "customer_engagement_segments.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "engagement_cluster": [0, 1, 2],
            "engagement_segment": ["Low", "Medium", "High"],
        }),
        "customer_satisfaction_proxy.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "satisfaction_score": [40, 50, 60],
        }),
        "customer_satisfaction_composite.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "satisfaction_score": [40, 50, 60],
        }),
        "customer_engagement_experience_scores.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "engagement_score": [40, 50, 60],
            "experience_score": [70, 80, 90],
        }),
        "customer_satisfaction_segments.parquet": pd.DataFrame({
            "MSISDN/Number": [1001, 1002, 1003],
            "satisfaction_segment": ["Low", "Medium", "High"],
        }),
    }

    for filename, df in datasets.items():
        df.to_parquet(tmp_path / filename, index=False)

    return datasets


# Feature loader tests

@pytest.mark.parametrize(
    "loader,filename",
    [
        (feature_store.load_customer_features, "customer_features.parquet"),
        (feature_store.load_experience_features, "customer_experience_features.parquet"),
        (feature_store.load_experience_segments, "customer_experience_segments.parquet"),
        (feature_store.load_engagement_segments, "customer_engagement_segments.parquet"),
        (feature_store.load_satisfaction_proxy, "customer_satisfaction_proxy.parquet"),
        (feature_store.load_satisfaction_composite, "customer_satisfaction_composite.parquet"),
        (feature_store.load_engagement_experience_scores, "customer_engagement_experience_scores.parquet"),
        (feature_store.load_satisfaction_segments, "customer_satisfaction_segments.parquet"),
    ],
)
def test_feature_loaders(feature_data, loader, filename):
    df = loader()

    assert df.shape[0] == 3
    assert "MSISDN/Number" in df.columns
    assert df.equals(feature_data[filename])


# Specific feature integrity tests

def test_load_engagement_segments(feature_data):
    df = feature_store.load_engagement_segments()

    assert df.shape == (3, 3)
    assert df["MSISDN/Number"].nunique() == 3
    assert df["engagement_segment"].notna().all()
    assert set(df["engagement_segment"]) == {"Low", "Medium", "High"}


def test_load_satisfaction_composite(feature_data):
    df = feature_store.load_satisfaction_composite()

    assert df.shape == (3, 2)
    assert "satisfaction_score" in df.columns


def test_load_engagement_experience_scores(feature_data):
    df = feature_store.load_engagement_experience_scores()

    assert df.shape == (3, 3)
    assert "engagement_score" in df.columns
    assert "experience_score" in df.columns


def test_load_satisfaction_segments(feature_data):
    df = feature_store.load_satisfaction_segments()

    assert df.shape == (3, 2)
    assert "satisfaction_segment" in df.columns


# Feature data validation tests

def test_validate_feature_data_success(feature_data):
    df = feature_store.load_customer_features()

    assert feature_store.validate_feature_data(df) is True


def test_validate_feature_data_detects_duplicates(feature_data):
    df = feature_store.load_customer_features()

    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate customer IDs detected."):
        feature_store.validate_feature_data(df)


def test_validate_feature_data_detects_missing_ids(feature_data):
    df = feature_store.load_customer_features()
    df.loc[0, "MSISDN/Number"] = None

    with pytest.raises(
        ValueError,
        match="Customer IDs contain missing values.",
    ):
        feature_store.validate_feature_data(df)


def test_validate_feature_data_detects_missing_column(feature_data):
    df = feature_store.load_customer_features()
    df = df.drop(columns=["MSISDN/Number"])

    with pytest.raises(ValueError, match="Missing customer ID column"):
        feature_store.validate_feature_data(df)


def test_validate_feature_data_detects_empty_dataframe():
    df = pd.DataFrame(columns=["MSISDN/Number"])

    with pytest.raises(ValueError, match="Feature DataFrame is empty."):
        feature_store.validate_feature_data(df)


# Missing-file handling

def test_missing_feature_file_raises_error(tmp_path, monkeypatch):
    monkeypatch.setattr(feature_store, "FEATURES_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="Feature file not found"):
        feature_store.load_customer_features()
