import pandas as pd
from pathlib import Path


def remove_summary_row(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the final aggregate summary row from the raw dataset.
    """
    if df.empty:
        raise ValueError("Input dataset is empty.")

    df_clean = df.iloc[:-1].copy()
    df_clean = df_clean.reset_index(drop=True)
    return df_clean


def restore_identifier_columns(
    df: pd.DataFrame,
    raw_data_path: str | Path
) -> pd.DataFrame:
    """
    Restore identifier columns from the raw CSV as strings
    to prevent loss of precision.
    """
    identifier_columns = [
        "Bearer Id",
        "IMSI",
        "MSISDN/Number",
        "IMEI"
    ]

    df_clean = df.copy()

    df_ids = pd.read_csv(
        raw_data_path,
        usecols=identifier_columns,
        dtype="string"
    )

    # Remove the final aggregate summary row
    df_ids = df_ids.iloc[:-1].copy()
    df_ids = df_ids.reset_index(drop=True)

    if len(df_clean) != len(df_ids):
        raise ValueError(
            "Session and identifier row counts do not match: "
            f"{len(df_clean)} != {len(df_ids)}"
        )

    for col in identifier_columns:
        df_clean[col] = df_ids[col].to_numpy()

    return df_clean


def convert_datetime_columns(
    df: pd.DataFrame,
    columns: list
) -> pd.DataFrame:
    """
    Convert specified columns into datetime format.
    """

    df_clean = df.copy()

    for col in columns:
        if col not in df_clean.columns:
            raise ValueError(f"Column not found: {col}")

        df_clean[col] = pd.to_datetime(
            df_clean[col],
            errors="coerce"
        )

    return df_clean

def convert_categorical_columns(
    df: pd.DataFrame,
    columns: list
) -> pd.DataFrame:
    """
    Convert specified columns into categorical data type.
    """

    df_clean = df.copy()

    for col in columns:
        if col not in df_clean.columns:
            raise ValueError(f"Column not found: {col}")

        df_clean[col] = df_clean[col].astype("category")

    return df_clean


def impute_missing_values(
    df: pd.DataFrame,
    strategy: dict
) -> pd.DataFrame:
    """
    Impute missing values using column-specific strategies.

    Supported strategies:
    - mean
    - median
    - mode
    - ('constant', value)
    """

    df_clean = df.copy()

    for col, method in strategy.items():

        if col not in df_clean.columns:
            raise ValueError(f"Column not found: {col}")

        if method == "mean":
            if not pd.api.types.is_numeric_dtype(df_clean[col]):
                raise TypeError(f"Mean imputation requires numeric column: {col}")

            value = df_clean[col].mean()

            if pd.isna(value):
                raise ValueError(
                    f"Cannot impute {col}: no valid value available."
        )

        elif method == "median":
            if not pd.api.types.is_numeric_dtype(df_clean[col]):
                raise TypeError(f"Median imputation requires numeric column: {col}")

            value = df_clean[col].median()

            if pd.isna(value):
                raise ValueError(f"Cannot impute {col}: no valid value available.")

        elif method == "mode":
            modes = df_clean[col].mode(dropna=True)

            if modes.empty:
                raise ValueError(f"No valid mode available for {col}")

            value = modes.iloc[0]

        elif isinstance(method, tuple) and method[0] == "constant":
            value = method[1]

        else:
            raise ValueError(f"Unsupported strategy for {col}: {method}")

        # Add a new category before filling categorical columns
        if isinstance(df_clean[col].dtype, pd.CategoricalDtype):
            if value not in df_clean[col].cat.categories:
                df_clean[col] = df_clean[col].cat.add_categories([value])

        df_clean[col] = df_clean[col].fillna(value)

    return df_clean



def preprocess_telecom_data(
    df: pd.DataFrame,
    raw_data_path: str
) -> pd.DataFrame:
    """
    Execute the complete telecom data preprocessing pipeline.
    """

    # 1. Remove aggregate summary row
    df_clean = remove_summary_row(df)

    # 2. Restore identifier columns
    df_clean = restore_identifier_columns(
        df_clean,
        raw_data_path
    )

    # 3. Convert datetime columns
    df_clean = convert_datetime_columns(
        df_clean,
        ["Start", "End"]
    )

    # 4. Convert categorical columns
    categorical_columns = [
        "Last Location Name",
        "Handset Manufacturer",
        "Handset Type"
    ]

    df_clean = convert_categorical_columns(
        df_clean,
        categorical_columns
    )

    # 5. Apply approved imputation strategies
    imputation_strategy = {
        "DL TP < 50 Kbps (%)": "mean",
        "50 Kbps < DL TP < 250 Kbps (%)": "mean",
        "250 Kbps < DL TP < 1 Mbps (%)": "mean",
        "DL TP > 1 Mbps (%)": "mean",
        "UL TP < 10 Kbps (%)": "mean",
        "10 Kbps < UL TP < 50 Kbps (%)": "mean",
        "50 Kbps < UL TP < 300 Kbps (%)": "mean",
        "UL TP > 300 Kbps (%)": "mean",
        "Nb of sec with Vol DL < 6250B": "mean",
        "Nb of sec with Vol UL < 1250B": "mean",
        "Handset Manufacturer": ("constant", "Unknown"),
        "Handset Type": ("constant", "Unknown")
    }

    df_clean = impute_missing_values(
        df_clean,
        imputation_strategy
    )

    return df_clean
