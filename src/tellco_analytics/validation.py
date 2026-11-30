
import pandas as pd


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: list[str]
) -> None:
    """
    Validate that all required columns exist in the dataset.

    Raises:
        ValueError: If one or more required columns are missing.
    """

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def validate_data_types(
    df: pd.DataFrame,
    expected_types: dict[str, str]
) -> None:
    """
    Validate that DataFrame columns have the expected data types.

    Raises:
        ValueError: If a column has an unexpected data type.
        ValueError: If an expected column is missing.
    """

    invalid_types = {}

    for column, expected_type in expected_types.items():

        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

        actual_type = str(df[column].dtype)

        if actual_type != expected_type:
            invalid_types[column] = {
                "expected": expected_type,
                "actual": actual_type
            }

    if invalid_types:
        raise ValueError(
            f"Data type validation failed: {invalid_types}"
        )



def validate_missing_values(
    df: pd.DataFrame,
    allowed_missing_columns: list[str] | None = None
) -> None:
    """
    Validate missing values against an explicit column policy.

    Missing values are allowed only in the specified columns.

    Raises:
        ValueError: If a policy column does not exist.
        ValueError: If unexpected missing values are found.
    """

    if allowed_missing_columns is None:
        allowed_missing_columns = []

    unknown_columns = [
        column
        for column in allowed_missing_columns
        if column not in df.columns
    ]

    if unknown_columns:
        raise ValueError(
            f"Allowed missing-value columns not found: {unknown_columns}"
        )

    missing_counts = df.isnull().sum()

    unexpected_missing = {
        column: int(count)
        for column, count in missing_counts.items()
        if count > 0 and column not in allowed_missing_columns
    }

    if unexpected_missing:
        raise ValueError(
            f"Unexpected missing values found: {unexpected_missing}"
        )


def validate_no_duplicates(df: pd.DataFrame) -> None:
    """
    Validate that the DataFrame contains no duplicate rows.

    Raises:
        ValueError: If duplicate rows are found.
    """

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        raise ValueError(
            f"Dataset contains {duplicate_count} duplicate rows."
        )


def validate_percentage_range(
    df: pd.DataFrame,
    columns: list[str]
) -> None:
    """
    Validate that percentage columns contain values
    between 0 and 100.
    """

    missing_columns = [
        column for column in columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Percentage columns not found: {missing_columns}"
        )

    invalid_values = (
        (df[columns] < 0) |
        (df[columns] > 100)
    )

    invalid_counts = invalid_values.sum()
    invalid_counts = invalid_counts[invalid_counts > 0]

    if not invalid_counts.empty:
        raise ValueError(
            f"Invalid percentage values found: "
            f"{invalid_counts.to_dict()}"
        )

def validate_timestamps(
    df: pd.DataFrame,
    start_column: str = "Start",
    end_column: str = "End"
) -> None:
    """
    Validate timestamp completeness and chronological order.
    """

    required_columns = [start_column, end_column]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Timestamp columns not found: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in timestamp columns."
        )

    invalid_order = df[end_column] < df[start_column]

    if invalid_order.any():
        raise ValueError(
            f"Found {int(invalid_order.sum())} sessions "
            "where End is earlier than Start."
        )