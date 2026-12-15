
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURES_DIR = PROJECT_ROOT / "data" / "features"


def _load_feature_file(filename: str) -> pd.DataFrame:
    """Load a Parquet feature file with file-existence validation."""
    file_path = FEATURES_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
        )

    return pd.read_parquet(file_path)


def load_customer_features() -> pd.DataFrame:
    """Load customer engagement features."""
    return _load_feature_file("customer_features.parquet")


def load_experience_features() -> pd.DataFrame:
    """Load customer network experience features."""
    return _load_feature_file("customer_experience_features.parquet")


def load_experience_segments() -> pd.DataFrame:
    """Load customer experience clustering results."""
    return _load_feature_file("customer_experience_segments.parquet")


def load_engagement_segments() -> pd.DataFrame:
    """Load customer engagement clustering results."""
    return _load_feature_file("customer_engagement_segments.parquet")


def load_satisfaction_proxy() -> pd.DataFrame:
    """Load exploratory customer satisfaction proxy."""
    return _load_feature_file("customer_satisfaction_proxy.parquet")


def load_satisfaction_composite() -> pd.DataFrame:
    """Load composite customer satisfaction scores."""
    return _load_feature_file("customer_satisfaction_composite.parquet")


def load_engagement_experience_scores() -> pd.DataFrame:
    """Load combined customer engagement and experience scores."""
    return _load_feature_file(
        "customer_engagement_experience_scores.parquet"
    )


def load_satisfaction_segments() -> pd.DataFrame:
    """Load final customer satisfaction clustering results."""
    return _load_feature_file("customer_satisfaction_segments.parquet")


def validate_feature_data(
    df: pd.DataFrame,
    customer_id_column: str = "MSISDN/Number"
) -> bool:
    """
    Validate basic integrity of customer feature data.

    Checks:
    - DataFrame is not empty.
    - Customer ID column exists.
    - Customer IDs contain no missing values.
    - Customer IDs are unique.
    """

    if df.empty:
        raise ValueError("Feature DataFrame is empty.")

    if customer_id_column not in df.columns:
        raise ValueError(
            f"Missing customer ID column: {customer_id_column}"
        )

    if df[customer_id_column].isna().any():
        raise ValueError("Customer IDs contain missing values.")

    if df[customer_id_column].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    return True
