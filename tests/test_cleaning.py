
import pandas as pd

from tellco_analytics.preprocessing.cleaning import (
    convert_categorical_columns,
    impute_missing_values,
    remove_summary_row,
    restore_identifier_columns,
    preprocess_telecom_data
)

def test_remove_summary_row():

    # Arrange: Create a small sample dataset
    sample_df = pd.DataFrame({
        "Customer": ["A", "B", "C"],
        "Usage": [100, 200, 300]
    })

    original_shape = sample_df.shape

    # Act: Execute the function
    result = remove_summary_row(sample_df)

    # Assert: Verify expected behaviour
    assert result.shape == (2, 2)

    assert result["Customer"].tolist() == ["A", "B"]

    assert result["Usage"].tolist() == [100, 200]

    assert result.index.tolist() == [0, 1]

    # Original DataFrame must remain unchanged
    assert sample_df.shape == original_shape

    assert len(sample_df) == 3


import pytest


def test_remove_summary_row_empty_dataframe():

    empty_df = pd.DataFrame()

    with pytest.raises(ValueError, match="Input dataset is empty"):
        remove_summary_row(empty_df)



from pathlib import Path



def test_restore_identifier_columns(tmp_path):

    # Arrange: Two raw rows (last row is treated as summary)
    raw_data = pd.DataFrame({
        "Bearer Id": ["123456789012345678", "999"],
        "IMSI": ["310150123456789", "999"],
        "MSISDN/Number": ["919876543210", "999"],
        "IMEI": ["123456789012345", "999"]
    })

    raw_path = tmp_path / "sample.csv"
    raw_data.to_csv(raw_path, index=False)

    # One session row because the final raw row is removed
    sample_df = pd.DataFrame({
        "Customer": ["A"]
    })

    # Act
    result = restore_identifier_columns(
        sample_df,
        str(raw_path)
    )

    # Assert
    identifier_columns = [
        "Bearer Id",
        "IMSI",
        "MSISDN/Number",
        "IMEI"
    ]

    assert result.shape == (1, 5)

    for col in identifier_columns:
        assert pd.api.types.is_string_dtype(result[col])

    assert result["Bearer Id"].iloc[0] == "123456789012345678"
    assert result["IMSI"].iloc[0] == "310150123456789"
    assert result["MSISDN/Number"].iloc[0] == "919876543210"
    assert result["IMEI"].iloc[0] == "123456789012345"

    # Original DataFrame remains unchanged
    assert sample_df.columns.tolist() == ["Customer"]


def test_restore_identifier_columns_row_mismatch(tmp_path):

    # Arrange: Three raw rows become two after summary removal
    raw_data = pd.DataFrame({
        "Bearer Id": ["111", "222", "999"],
        "IMSI": ["111", "222", "999"],
        "MSISDN/Number": ["111", "222", "999"],
        "IMEI": ["111", "222", "999"]
    })

    raw_path = tmp_path / "sample.csv"
    raw_data.to_csv(raw_path, index=False)

    # One session row, but two identifier rows remain
    sample_df = pd.DataFrame({
        "Customer": ["A"]
    })

    # Assert
    with pytest.raises(
        ValueError,
        match="row counts do not match"
    ):
        restore_identifier_columns(
            sample_df,
            str(raw_path)
        )


import pandas as pd
import pytest

from tellco_analytics.preprocessing.cleaning import (
    convert_datetime_columns,
)


def test_convert_datetime_columns():
    df = pd.DataFrame({
        "Start": ["2019-04-01 10:30:00", "2019-04-02 11:45:00"],
        "End": ["2019-04-01 10:35:00", "2019-04-02 11:50:00"],
    })

    result = convert_datetime_columns(df, ["Start", "End"])

    assert pd.api.types.is_datetime64_any_dtype(result["Start"])
    assert pd.api.types.is_datetime64_any_dtype(result["End"])
    assert result.loc[0, "Start"] == pd.Timestamp("2019-04-01 10:30:00")

    # Original DataFrame should remain unchanged
    assert pd.api.types.is_string_dtype(df["Start"])


def test_convert_datetime_columns_invalid_column():
    df = pd.DataFrame({
        "Start": ["2019-04-01 10:30:00"]
    })

    with pytest.raises(ValueError, match="not found"):
        convert_datetime_columns(df, ["InvalidColumn"])

def test_convert_categorical_columns():
    df = pd.DataFrame({
        "Handset Manufacturer": ["Apple", "Samsung", "Apple"],
        "Handset Type": ["iPhone 13", "Galaxy S21", "iPhone 12"],
    })

    result = convert_categorical_columns(
        df,
        ["Handset Manufacturer", "Handset Type"]
    )

    assert isinstance(
        result["Handset Manufacturer"].dtype,
        pd.CategoricalDtype
    )

    assert isinstance(
        result["Handset Type"].dtype,
        pd.CategoricalDtype
    )

    # Original DataFrame should remain unchanged
    assert pd.api.types.is_string_dtype(
    df["Handset Manufacturer"]
)


def test_convert_categorical_columns_invalid_column():
    df = pd.DataFrame({
        "Handset Manufacturer": ["Apple", "Samsung"]
    })

    with pytest.raises(ValueError, match="not found"):
        convert_categorical_columns(df, ["InvalidColumn"])


def test_impute_missing_values_mean():
    df = pd.DataFrame({
        "Score": [10, 20, None, 40]
    })

    result = impute_missing_values(df, {"Score": "mean"})

    assert result["Score"].isna().sum() == 0
    assert result.loc[2, "Score"] == pytest.approx(70 / 3)
    assert df["Score"].isna().sum() == 1


def test_impute_missing_values_median():
    df = pd.DataFrame({
        "Score": [10, 20, None, 40]
    })

    result = impute_missing_values(df, {"Score": "median"})

    assert result.loc[2, "Score"] == 20


def test_impute_missing_values_mode():
    df = pd.DataFrame({
        "City": ["Delhi", "Mumbai", None, "Delhi"]
    })

    result = impute_missing_values(df, {"City": "mode"})

    assert result.loc[2, "City"] == "Delhi"
    assert result["City"].isna().sum() == 0


def test_impute_missing_values_constant():
    df = pd.DataFrame({
        "Handset": pd.Series(
            ["Apple", "Samsung", None],
            dtype="category"
        )
    })

    result = impute_missing_values(
        df,
        {"Handset": ("constant", "Unknown")}
    )

    assert result.loc[2, "Handset"] == "Unknown"
    assert result["Handset"].isna().sum() == 0
    assert isinstance(result["Handset"].dtype, pd.CategoricalDtype)


def test_preprocess_telecom_data(tmp_path):

    # Create a small raw CSV with 2 sessions + 1 summary row
    raw_df = pd.DataFrame({
        "Bearer Id": ["1001", "1002", "summary"],
        "IMSI": ["123456789012345", "123456789012346", "summary"],
        "MSISDN/Number": ["9876543210", "9876543211", "summary"],
        "IMEI": ["111111111111111", "222222222222222", "summary"],
    })

    raw_path = tmp_path / "raw_data.csv"
    raw_df.to_csv(raw_path, index=False)

    # Create the input DataFrame
    df = pd.DataFrame({
        "Bearer Id": [1001.0, 1002.0, None],
        "IMSI": [123456789012345.0, 123456789012346.0, None],
        "MSISDN/Number": [9876543210.0, 9876543211.0, None],
        "IMEI": [111111111111111.0, 222222222222222.0, None],

        "Start": ["2019-04-01", "2019-04-02", None],
        "End": ["2019-04-01", "2019-04-02", None],

        "Last Location Name": ["Loc1", "Loc2", None],
        "Handset Manufacturer": ["Apple", None, None],
        "Handset Type": ["iPhone", None, None],

        "DL TP < 50 Kbps (%)": [90.0, None, None],
        "50 Kbps < DL TP < 250 Kbps (%)": [5.0, 5.0, None],
        "250 Kbps < DL TP < 1 Mbps (%)": [3.0, 3.0, None],
        "DL TP > 1 Mbps (%)": [2.0, 2.0, None],

        "UL TP < 10 Kbps (%)": [90.0, None, None],
        "10 Kbps < UL TP < 50 Kbps (%)": [5.0, 5.0, None],
        "50 Kbps < UL TP < 300 Kbps (%)": [3.0, 3.0, None],
        "UL TP > 300 Kbps (%)": [2.0, 2.0, None],

        "Nb of sec with Vol DL < 6250B": [10.0, None, None],
        "Nb of sec with Vol UL < 1250B": [20.0, None, None],
    })

    original_df = df.copy(deep=True)

    result = preprocess_telecom_data(df, str(raw_path))

    pd.testing.assert_frame_equal(df, original_df)

    # 1. Summary row removed
    assert result.shape[0] == 2

    # 2. Identifiers restored as strings
    assert result["MSISDN/Number"].tolist() == [
        "9876543210",
        "9876543211"
    ]

    # 3. Datetime conversion
    assert pd.api.types.is_datetime64_any_dtype(result["Start"])

    # 4. Categorical conversion
    assert isinstance(
        result["Handset Manufacturer"].dtype,
        pd.CategoricalDtype
    )

    # 5. Missing values imputed
    assert result["DL TP < 50 Kbps (%)"].isna().sum() == 0
    assert result["Handset Manufacturer"].isna().sum() == 0
    assert result["Handset Type"].isna().sum() == 0

    # 6. High-missing network fields remain untouched
    assert "Avg RTT DL (ms)" not in result.columns

def test_mean_imputation_non_numeric_column():
    df = pd.DataFrame({
        "City": ["Delhi", None, "Mumbai"]
    })

    with pytest.raises(TypeError, match="Mean imputation requires numeric"):
        impute_missing_values(df, {"City": "mean"})

def test_median_imputation_non_numeric_column():
    df = pd.DataFrame({
        "City": ["Delhi", None, "Mumbai"]
    })

    with pytest.raises(TypeError, match="Median imputation requires numeric"):
        impute_missing_values(df, {"City": "median"})

def test_mean_imputation_all_missing():
    df = pd.DataFrame({
        "Score": pd.Series([None, None, None], dtype="float64")
    })

    with pytest.raises(ValueError, match="no valid value"):
        impute_missing_values(df, {"Score": "mean"})


def test_median_imputation_all_missing():
    df = pd.DataFrame({
        "Score": pd.Series([None, None, None], dtype="float64")
    })

    with pytest.raises(ValueError, match="no valid value"):
        impute_missing_values(df, {"Score": "median"})


def test_mode_imputation_all_missing():
    df = pd.DataFrame({
        "Category": pd.Series([None, None], dtype="object")
    })

    with pytest.raises(ValueError, match="No valid mode available"):
        impute_missing_values(df, {"Category": "mode"})


def test_imputation_missing_column():
    df = pd.DataFrame({"Score": [10.0, None, 30.0]})

    with pytest.raises(ValueError, match="Column not found"):
        impute_missing_values(df, {"Missing": "mean"})


def test_unsupported_imputation_strategy():
    df = pd.DataFrame({"Score": [10.0, None, 30.0]})

    with pytest.raises(ValueError, match="Unsupported strategy"):
        impute_missing_values(df, {"Score": "unknown"})