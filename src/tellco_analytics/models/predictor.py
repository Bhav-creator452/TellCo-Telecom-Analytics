
from pathlib import Path
import joblib
import numpy as np


# Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest_satisfaction_proxy.pkl"
)

# Features expected by the trained model
APPLICATION_FEATURES = [
    "Social Media_application_mix_percentage",
    "Google_application_mix_percentage",
    "Email_application_mix_percentage",
    "Youtube_application_mix_percentage",
    "Netflix_application_mix_percentage",
    "Gaming_application_mix_percentage",
    "Other_application_mix_percentage"
]


def load_model():
    """
    Load the trained Random Forest model.

    Returns:
        RandomForestRegressor: Trained model.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


import pandas as pd


def validate_input_data(df):
    """
    Validate application-mix input data.

    Returns:
        bool: True when input data is valid.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        col for col in APPLICATION_FEATURES
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    if df[APPLICATION_FEATURES].isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not df[APPLICATION_FEATURES].apply(
        lambda col: pd.api.types.is_numeric_dtype(col)
    ).all():
        raise TypeError("All application features must be numeric.")

    if not df[APPLICATION_FEATURES].apply(
        lambda col: col.between(0, 100).all()
    ).all():
        raise ValueError(
            "Application percentages must be between 0 and 100."
        )

    return True



def predict(df):
    """
    Generate satisfaction proxy predictions.

    Args:
        df (pd.DataFrame): Customer application-mix features.

    Returns:
        np.ndarray: Predicted satisfaction proxy scores.
    """

    # Validate incoming data
    validate_input_data(df)

    # Load trained model
    model = load_model()

    # Select features in the exact training order
    input_features = df[APPLICATION_FEATURES]

    # Generate predictions
    predictions = model.predict(input_features)

    return predictions
