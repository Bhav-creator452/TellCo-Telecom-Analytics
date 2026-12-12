# TellCo Telecom Analytics

An end-to-end Telecom User Analytics and Machine Learning platform developed as part of the NextHikes Data Science Internship.

## Project Overview

This project analyzes telecom xDR (data session records) to understand customer behavior, engagement, network experience, and satisfaction.

The objective is to extract actionable business insights and evaluate growth opportunities for TellCo, a mobile service provider.

## Analytical Modules

1. **User Overview Analysis** – Customer behavior, handset analysis, application usage and exploratory data analysis.
2. **User Engagement Analysis** – Customer engagement metrics, segmentation and K-means clustering.
3. **User Experience Analysis** – Network performance, TCP retransmission, RTT, throughput and handset analysis.
4. **User Satisfaction Analysis** – Customer scoring, satisfaction prediction and segmentation.

## Technology Stack

- Python
- Pandas and NumPy
- Matplotlib, Seaborn and Plotly
- Scikit-learn
- Streamlit
- MLflow
- Pytest
- Docker
- GitHub Actions

## Project Structure

The project follows a modular Python package architecture with separate components for data ingestion, preprocessing, feature engineering, analytics, machine learning, visualization, testing and deployment.

## Development Status

Currently in development.


## Reusable Feature Store

The project includes a reusable feature store module for loading
pre-engineered customer-level datasets.

### Available datasets

| Dataset | Customers | Features |
|---|---:|---:|
| Customer Engagement | 106,856 | 33 |
| Customer Experience | 106,856 | 12 |
| Experience Segments | 88,312 | 2 |
| Satisfaction Proxy | 88,312 | 10 |

### Usage

```python
from tellco_analytics.features import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_satisfaction_proxy,
    validate_feature_data,
)

engagement = load_customer_features()
experience = load_experience_features()
segments = load_experience_segments()
satisfaction = load_satisfaction_proxy()

validate_feature_data(engagement)
```

### Data integrity checks

The feature store validates:

- Customer ID column existence.
- Missing customer identifiers.
- Duplicate customer identifiers.
- Missing feature files.

### Testing

Run the complete test suite:

```bash
python -m pytest tests/ --cov=tellco_analytics --cov-report=term-missing
```

Latest result: **47 tests passed, 100% code coverage.**


## Docker Deployment

The TellCo Telecom Analytics API can be containerized using Docker. This allows the application and its dependencies to run in an isolated, reproducible environment.

### Prerequisites
- Docker Desktop installed and running.
- The trained model file available at `models/random_forest_satisfaction_proxy.pkl`.

### Build the Docker Image

From the project root directory, run:

```bash
docker build -t tellco-analytics:day16 .
```

### Run the Container

```bash
docker run -d --name tellco-api -p 8000:8000 tellco-analytics:day16
```

### Access the API

- API health check: http://localhost:8000/
- Interactive API documentation: http://localhost:8000/docs

### Test the Deployment

The API supports:
- `GET /` — Health check
- `POST /predict` — Single customer proxy-score prediction
- `POST /predict/batch` — Batch proxy-score prediction

Input validation checks that application percentages are numeric, within the 0–100 range, and sum to approximately 100%.

### Stop and Remove the Container

```bash
docker stop tellco-api
docker rm tellco-api
```

### Dependency Compatibility

The Docker environment pins scikit-learn to version `1.9.1`, matching the version used to train and serialize the model. This avoids model-loading compatibility errors during deployment.

## Author

Bhavdeep Kaur