import pandas as pd
import pytest

from tellco_analytics.validation import (
    validate_required_columns
)


def test_validate_required_columns_success():

    df = pd.DataFrame({
        "Customer": ["A", "B"],
        "Traffic": [100, 200]
    })

    required_columns = ["Customer", "Traffic"]

    validate_required_columns(df, required_columns)


def test_validate_required_columns_missing():

    df = pd.DataFrame({
        "Customer": ["A", "B"]
    })

    required_columns = ["Customer", "Traffic"]

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_required_columns(df, required_columns)


from tellco_analytics.validation import validate_data_types


def test_validate_data_types_success():

    df = pd.DataFrame({
        "Customer": pd.Series(["A", "B"], dtype="str"),
        "Traffic": [100, 200]
    })

    expected_types = {
        "Customer": "str",
        "Traffic": "int64"
    }

    validate_data_types(df, expected_types)


def test_validate_data_types_invalid():

    df = pd.DataFrame({
        "Traffic": ["100", "200"]
    })

    expected_types = {
        "Traffic": "int64"
    }

    with pytest.raises(ValueError, match="Data type validation failed"):
        validate_data_types(df, expected_types)


def test_validate_data_types_missing_column():

    df = pd.DataFrame({
        "Customer": ["A", "B"]
    })

    expected_types = {
        "Traffic": "int64"
    }

    with pytest.raises(ValueError, match="Column not found"):
        validate_data_types(df, expected_types)


from tellco_analytics.validation import validate_missing_values


def test_validate_missing_values_success():

    df = pd.DataFrame({
        "Customer": ["A", "B", None],
        "Traffic": [100, 200, 300]
    })

    validate_missing_values(
        df,
        allowed_missing_columns=["Customer"]
    )


def test_validate_missing_values_unexpected():

    df = pd.DataFrame({
        "Customer": ["A", None],
        "Traffic": [100, None]
    })

    with pytest.raises(
        ValueError,
        match="Unexpected missing values found"
    ):
        validate_missing_values(
            df,
            allowed_missing_columns=["Customer"]
        )


def test_validate_missing_values_unknown_column():

    df = pd.DataFrame({
        "Customer": ["A", "B"]
    })

    with pytest.raises(
        ValueError,
        match="Allowed missing-value columns not found"
    ):
        validate_missing_values(
            df,
            allowed_missing_columns=["Unknown"]
        )

from tellco_analytics.validation import validate_no_duplicates


def test_validate_no_duplicates_success():

    df = pd.DataFrame({
        "Customer": ["A", "B", "C"],
        "Traffic": [100, 200, 300]
    })

    validate_no_duplicates(df)


def test_validate_no_duplicates_failure():

    df = pd.DataFrame({
        "Customer": ["A", "B", "A"],
        "Traffic": [100, 200, 100]
    })

    with pytest.raises(
        ValueError,
        match="Dataset contains 1 duplicate rows"
    ):
        validate_no_duplicates(df)


from tellco_analytics.validation import validate_percentage_range


def test_validate_percentage_range_success():

    df = pd.DataFrame({
        "Download (%)": [0, 50, 100]
    })

    validate_percentage_range(
        df,
        ["Download (%)"]
    )


def test_validate_percentage_range_invalid():

    df = pd.DataFrame({
        "Download (%)": [50, -5, 120]
    })

    with pytest.raises(
        ValueError,
        match="Invalid percentage values found"
    ):
        validate_percentage_range(
            df,
            ["Download (%)"]
        )


def test_validate_percentage_range_missing_column():

    df = pd.DataFrame({
        "Download (%)": [50, 100]
    })

    with pytest.raises(
        ValueError,
        match="Percentage columns not found"
    ):
        validate_percentage_range(
            df,
            ["Upload (%)"]
        )


from tellco_analytics.validation import validate_timestamps


def test_validate_timestamps_success():

    df = pd.DataFrame({
        "Start": pd.to_datetime([
            "2019-04-01 10:00:00"
        ]),
        "End": pd.to_datetime([
            "2019-04-01 11:00:00"
        ])
    })

    validate_timestamps(df)


def test_validate_timestamps_missing_values():

    df = pd.DataFrame({
        "Start": pd.to_datetime([
            "2019-04-01 10:00:00"
        ]),
        "End": pd.to_datetime([None])
    })

    with pytest.raises(
        ValueError,
        match="Missing values found"
    ):
        validate_timestamps(df)


def test_validate_timestamps_invalid_order():

    df = pd.DataFrame({
        "Start": pd.to_datetime([
            "2019-04-01 12:00:00"
        ]),
        "End": pd.to_datetime([
            "2019-04-01 11:00:00"
        ])
    })

    with pytest.raises(
        ValueError,
        match="End is earlier than Start"
    ):
        validate_timestamps(df)


def test_validate_timestamps_missing_column():

    df = pd.DataFrame({
        "Start": pd.to_datetime([
            "2019-04-01 10:00:00"
        ])
    })

    with pytest.raises(
        ValueError,
        match="Timestamp columns not found"
    ):
        validate_timestamps(df)


def test_validate_missing_values_default_policy():

    df = pd.DataFrame({
        "Customer": ["A", None],
        "Traffic": [100, 200]
    })

    with pytest.raises(
        ValueError,
        match="Unexpected missing values found"
    ):
        validate_missing_values(df)