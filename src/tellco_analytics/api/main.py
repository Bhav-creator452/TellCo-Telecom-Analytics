from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator
import pandas as pd
from typing import List

from tellco_analytics.models.predictor import predict

app = FastAPI(
    title="TellCo Telecom Analytics API",
    description=(
        "API for predicting exploratory customer "
        "satisfaction proxy scores."
    ),
    version="1.0.0"
)

class CustomerFeatures(BaseModel):
    social_media: float = Field(ge=0, le=100)
    google: float = Field(ge=0, le=100)
    email: float = Field(ge=0, le=100)
    youtube: float = Field(ge=0, le=100)
    netflix: float = Field(ge=0, le=100)
    gaming: float = Field(ge=0, le=100)
    other: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def validate_application_mix(self):
        total = (
            self.social_media
            + self.google
            + self.email
            + self.youtube
            + self.netflix
            + self.gaming
            + self.other
        )

        if abs(total - 100) > 0.1:
            raise ValueError(
                "Application mix percentages must sum to 100."
            )

        return self

class BatchCustomerFeatures(BaseModel):
    customers: List[CustomerFeatures] = Field(min_length=1)

@app.get("/")
def home():
    return {
        "message": "TellCo Telecom Analytics API is running!",
        "status": "healthy"
    }

@app.post("/predict")
def predict_customer(features: CustomerFeatures):

    input_data = pd.DataFrame([{
        "Social Media_application_mix_percentage": features.social_media,
        "Google_application_mix_percentage": features.google,
        "Email_application_mix_percentage": features.email,
        "Youtube_application_mix_percentage": features.youtube,
        "Netflix_application_mix_percentage": features.netflix,
        "Gaming_application_mix_percentage": features.gaming,
        "Other_application_mix_percentage": features.other,
    }])

    prediction = predict(input_data)

    return {
        "predicted_satisfaction_proxy_score": float(prediction[0])
    }

@app.post("/predict/batch")
def predict_batch(batch: BatchCustomerFeatures):

    input_data = pd.DataFrame([
        {
            "Social Media_application_mix_percentage": customer.social_media,
            "Google_application_mix_percentage": customer.google,
            "Email_application_mix_percentage": customer.email,
            "Youtube_application_mix_percentage": customer.youtube,
            "Netflix_application_mix_percentage": customer.netflix,
            "Gaming_application_mix_percentage": customer.gaming,
            "Other_application_mix_percentage": customer.other,
        }
        for customer in batch.customers
    ])

    predictions = predict(input_data)

    return {
        "number_of_customers": len(predictions),
        "predicted_satisfaction_proxy_scores": [
            float(score) for score in predictions
        ]
    }