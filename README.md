# TellCo Telecom Analytics

An end-to-end Telecom User Analytics and Machine Learning platform developed as part of the NextHikes Data Science Internship.

The project analyzes telecom customer data to understand user behavior, engagement, network experience, and customer satisfaction indicators. It combines exploratory data analysis, machine learning, feature engineering, interactive visualization, API development, Docker, and automated testing.

## Project Overview

TellCo Telecom Analytics aims to transform telecom session records (xDR data) into actionable insights that can support customer understanding and business decision-making.

The project covers four major analytical areas:

1. **User Overview Analysis** – Customer behavior, handset analysis, application usage, and exploratory data analysis.
2. **User Engagement Analysis** – Customer activity metrics, engagement scoring, and K-means clustering.
3. **User Experience Analysis** – Network performance analysis, TCP retransmission, RTT, throughput, and handset performance.
4. **User Satisfaction Analysis** – Satisfaction proxy construction, customer scoring, regression-based prediction, and segmentation.

## Key Features

- Telecom customer-level exploratory data analysis.
- Engagement and experience feature engineering.
- K-means customer segmentation.
- Network performance analysis.
- Customer satisfaction proxy scoring.
- Random Forest regression model.
- Reusable Parquet-based feature store.
- Interactive Streamlit dashboard.
- FastAPI prediction endpoints.
- Docker-based API deployment.
- Automated testing with pytest.
- Continuous Integration using GitHub Actions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.13 |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| API | FastAPI, Uvicorn |
| Experiment Tracking | MLflow |
| Model Serialization | Joblib |
| Data Storage | Parquet, CSV |
| Testing | Pytest, pytest-cov |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

## Machine Learning Results

A Random Forest regression model was developed to predict a customer satisfaction proxy using application usage features.

**Model configuration:**

- Algorithm: Random Forest Regressor
- Number of estimators: 100
- Maximum depth: 12
- Minimum samples split: 10
- Minimum samples leaf: 5

**Evaluation results:**

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 8.8810 |
| Root Mean Squared Error (RMSE) | 11.1475 |
| R-squared (R²) | 0.3729 |

The target represents a constructed satisfaction proxy, not independently collected customer satisfaction ground truth. Therefore, these metrics measure performance against the project's proxy target.

MLflow was used to track experiments and model performance.

## Reusable Feature Store

The project includes a modular feature store for loading pre-engineered customer-level datasets from Parquet files.

### Available datasets

| Dataset | Customers | Features |
|---|---:|---:|
| Customer Engagement | 106,856 | 33 |
| Customer Experience | 106,856 | 12 |
| Experience Segments | 88,312 | 2 |
| Engagement Segments | 106,856 | 3 |
| Satisfaction Proxy | 88,312 | 10 |
| Satisfaction Composite | 88,312 | 4 |
| Engagement-Experience Scores | 88,312 | 5 |
| Satisfaction Segments | 88,312 | 6 |

### Example usage

```python
from tellco_analytics.features import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_engagement_segments,
    load_satisfaction_proxy,
    load_satisfaction_composite,
    load_engagement_experience_scores,
    load_satisfaction_segments,
    validate_feature_data,
)

engagement = load_customer_features()
experience = load_experience_features()
experience_segments = load_experience_segments()
engagement_segments = load_engagement_segments()
satisfaction = load_satisfaction_proxy()
composite = load_satisfaction_composite()
combined_scores = load_engagement_experience_scores()
satisfaction_segments = load_satisfaction_segments()

validate_feature_data(engagement)
```

### Data integrity checks

The feature store validates:

- Feature file existence.
- Customer ID column existence.
- Missing customer identifiers.
- Duplicate customer identifiers.
- Empty DataFrames.

**Note:** Generated datasets are stored locally and are not included in the Git repository. The feature files must be generated or supplied locally before running workflows that depend on them.

## Interactive Dashboard

The project includes a Streamlit dashboard with four analytical sections:

- Overview
- Engagement
- Experience
- Satisfaction

### Run the dashboard

Install the project dependencies, ensure the required feature datasets are available, and execute:

```bash
streamlit run dashboard/app.py
```

The dashboard provides interactive access to customer analytics and visualizations.

## FastAPI Prediction Service

The project provides a FastAPI service for customer satisfaction proxy predictions.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Single customer prediction |
| POST | `/predict/batch` | Batch customer predictions |
| GET | `/docs` | Interactive API documentation |

The prediction API validates application usage percentages, including numeric inputs, permitted ranges, and percentage totals.

### Run locally

```bash
uvicorn tellco_analytics.api.main:app --reload
```

API documentation:

http://localhost:8000/docs

## Docker Deployment

The FastAPI prediction service can be deployed using Docker.

### Prerequisites

- Docker Desktop installed and running.
- Trained model available at:

`models/random_forest_satisfaction_proxy.pkl`

### Build the image

```bash
docker build -t tellco-analytics:latest .
```

### Run the container

```bash
docker run -d --name tellco-api -p 8000:8000 tellco-analytics:latest
```

### Access the API

- Health check: http://localhost:8000/
- API documentation: http://localhost:8000/docs

### Stop and remove the container

```bash
docker stop tellco-api
docker rm tellco-api
```

The Dockerfile packages the FastAPI service and its trained model. The Streamlit dashboard is run separately.

## Testing and Code Coverage

The project uses pytest for automated testing.

The test suite covers:

- API endpoints and input validation.
- Data cleaning.
- Feature store loading and integrity checks.
- Model prediction functionality.
- Data validation.

### Run tests

Install the optional test dependencies:

```bash
pip install -e ".[test]"
```

Execute:

```bash
pytest --cov=src/tellco_analytics --cov-report=term-missing
```

### Latest local test results

| Measurement | Result |
|---|---:|
| Tests passed | 74 |
| Tests failed | 0 |
| Statements | 225 |
| Code coverage | 100% |

## Continuous Integration

GitHub Actions is configured to automatically execute the test suite when changes are pushed to the `main` branch or when pull requests target `main`.

The CI workflow:

1. Checks out the repository.
2. Sets up Python 3.13.
3. Installs project and test dependencies.
4. Runs pytest with coverage reporting.

**Latest CI status:** Successful.

Workflow configuration:

`.github/workflows/ci.yml`

## Project Structure

```text
TellCo-Telecom-Analytics/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── configs/
├── dashboard/
│   ├── app.py
│   ├── pages/
│   └── utils/
│
├── data/
│   └── features/
│
├── models/
│   └── random_forest_satisfaction_proxy.pkl
│
├── notebooks/
├── reports/
│   ├── figures/
│   └── tables/
│
├── src/
│   └── tellco_analytics/
│       ├── api/
│       ├── features/
│       ├── models/
│       ├── preprocessing/
│       └── validation.py
│
├── tests/
├── Dockerfile
├── .dockerignore
├── .gitignore
├── pyproject.toml
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bhav-creator452/TellCo-Telecom-Analytics.git
cd TellCo-Telecom-Analytics
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install the project

```bash
pip install -e ".[test]"
```

### 4. Run the test suite

```bash
pytest --cov=src/tellco_analytics --cov-report=term-missing
```

To run the dashboard or access the feature store, make sure the required local Parquet datasets are available.

## Author

**Bhavdeep Kaur**

BCA Student | Aspiring Data Scientist / ML Engineer

GitHub: [Bhav-creator452](https://github.com/Bhav-creator452)

Project Repository: [TellCo Telecom Analytics](https://github.com/Bhav-creator452/TellCo-Telecom-Analytics)

Developed as part of the NextHikes Data Science Internship.
