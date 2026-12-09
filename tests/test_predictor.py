import numpy as np
import pandas as pd
import pytest

from tellco_analytics.models.predictor import (
    APPLICATION_FEATURES,
    load_model,
    validate_input_data,
    predict,
)


def create_sample_input():
    """Create valid application-mix input for testing."""
    return pd.DataFrame([{
        "Social Media_application_mix_percentage": 10,
        "Google_application_mix_percentage": 10,
        "Email_application_mix_percentage": 5,
        "Youtube_application_mix_percentage": 15,
        "Netflix_application_mix_percentage": 10,
        "Gaming_application_mix_percentage": 25,
        "Other_application_mix_percentage": 25,
    }])


def test_load_model():
    model = load_model()

    assert model is not None
    assert model.n_estimators == 100


def test_validate_valid_input():
    df = create_sample_input()

    result = validate_input_data(df)

    assert result is True

def test_validate_missing_feature():
    df = create_sample_input()

    df = df.drop(columns=["Gaming_application_mix_percentage"])

    with pytest.raises(ValueError, match="Missing required features"):
        validate_input_data(df)


def test_validate_missing_values():
    df = create_sample_input()

    df.loc[0, "Google_application_mix_percentage"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        validate_input_data(df)


def test_validate_non_numeric_values():
    df = create_sample_input()

    df["Email_application_mix_percentage"] = (
        df["Email_application_mix_percentage"].astype(object)
    )
    df.loc[0, "Email_application_mix_percentage"] = "invalid"

    with pytest.raises(TypeError, match="must be numeric"):
        validate_input_data(df)


def test_validate_percentage_out_of_range():
    df = create_sample_input()

    df.loc[0, "Gaming_application_mix_percentage"] = 150

    with pytest.raises(ValueError, match="between 0 and 100"):
        validate_input_data(df)


def test_validate_empty_dataframe():
    df = create_sample_input().iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_input_data(df)

def test_predict_single_customer():
    df = create_sample_input()

    predictions = predict(df)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


def test_predict_multiple_customers():
    df = pd.concat(
        [create_sample_input()] * 3,
        ignore_index=True
    )

    predictions = predict(df)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == 3
    assert np.isfinite(predictions).all()


def test_load_model_file_not_found(monkeypatch, tmp_path):
    missing_model_path = tmp_path / "missing_model.pkl"

    monkeypatch.setattr(
        "tellco_analytics.models.predictor.MODEL_PATH",
        missing_model_path
    )

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        load_model()

def test_validate_non_dataframe_input():
    invalid_input = [10, 20, 30]

    with pytest.raises(TypeError, match="Input must be a pandas DataFrame"):
        validate_input_data(invalid_input)