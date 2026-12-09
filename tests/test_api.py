from fastapi.testclient import TestClient

from tellco_analytics.api.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_single_prediction_endpoint():
    payload = {
        "social_media": 10,
        "google": 10,
        "email": 5,
        "youtube": 15,
        "netflix": 10,
        "gaming": 25,
        "other": 25
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_satisfaction_proxy_score" in result
    assert isinstance(
        result["predicted_satisfaction_proxy_score"], float
    )

def test_batch_prediction_endpoint():
    payload = {
        "customers": [
            {
                "social_media": 10,
                "google": 10,
                "email": 5,
                "youtube": 15,
                "netflix": 10,
                "gaming": 25,
                "other": 25
            },
            {
                "social_media": 15,
                "google": 10,
                "email": 5,
                "youtube": 10,
                "netflix": 10,
                "gaming": 30,
                "other": 20
            },
            {
                "social_media": 5,
                "google": 15,
                "email": 10,
                "youtube": 10,
                "netflix": 15,
                "gaming": 20,
                "other": 25
            }
        ]
    }

    response = client.post("/predict/batch", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["number_of_customers"] == 3
    assert len(result["predicted_satisfaction_proxy_scores"]) == 3


def test_prediction_rejects_percentage_above_100():
    payload = {
        "social_media": 10,
        "google": 10,
        "email": 5,
        "youtube": 15,
        "netflix": 10,
        "gaming": 125,
        "other": 25
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_rejects_invalid_percentage_sum():
    payload = {
        "social_media": 10,
        "google": 10,
        "email": 5,
        "youtube": 15,
        "netflix": 10,
        "gaming": 20,
        "other": 20
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_rejects_missing_feature():
    payload = {
        "social_media": 10,
        "google": 10,
        "email": 5,
        "youtube": 15,
        "netflix": 10,
        "gaming": 25
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_batch_prediction_rejects_empty_list():
    response = client.post(
        "/predict/batch",
        json={"customers": []}
    )

    assert response.status_code == 422