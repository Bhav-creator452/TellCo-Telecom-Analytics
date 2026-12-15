# TellCo Telecom Analytics - System Architecture

```mermaid
flowchart TD

    subgraph DATA["1. Data Processing and Feature Engineering"]
        A["Raw Telecom XDR Dataset<br/>150,000 records - 55 columns"]
        B["Data Preprocessing<br/>Cleaning and validation"]
        C["Feature Engineering<br/>Customer-level aggregation"]
        D[("Parquet Feature Store<br/>Customer and application features")]

        A --> B --> C --> D
    end

    subgraph ANALYTICS["2. Analytics and Dashboard"]
        E["Exploratory Data Analysis<br/>Usage - Network - Handsets"]
        F["Customer Analytics<br/>Engagement - Experience<br/>Satisfaction proxy and segments"]

        G["Dashboard Data Loader<br/>Four Parquet datasets<br/>Streamlit cache_data"]
        H["Streamlit Dashboard<br/>Overview - Engagement<br/>Experience - Satisfaction"]

        D --> E
        D --> F
        D --> G --> H
    end

    subgraph TRAINING["3. Day 13 Model Training and Day 14 Tracking"]
        I["Training Dataset<br/>7 Application Mix Features<br/>Satisfaction Proxy Target"]
        J["Model Training<br/>Baseline - Linear Regression<br/>Random Forest - Gradient Boosting"]
        K["Model Evaluation<br/>MAE: 8.88<br/>RMSE: 11.15<br/>R-squared: 0.373"]
        L["Saved Model A<br/>random_forest_satisfaction_proxy.pkl"]
        M["MLflow Experiment Tracking<br/>Parameters - Metrics - Model"]

        F --> I
        I --> J --> K --> L
        J --> M
    end

    subgraph SERVING["4. FastAPI Prediction and Docker"]
        N["FastAPI Request"]
        O["Pydantic Input Validation<br/>Feature range and sum checks"]
        P["predictor.py<br/>Feature validation<br/>Joblib model loading"]
        Q["Random Forest Prediction"]
        R["Prediction Response<br/>Single or batch"]

        S["Docker Image and Container<br/>FastAPI service"]

        L --> P
        N --> O --> P --> Q --> R
        P --> S
    end

    subgraph EXPERIMENT["5. Day 22 Separate Experimental Model"]
        T["Application Mix Features"]
        U["Composite Satisfaction Target<br/>Mean of Engagement and Experience"]
        V["Random Forest Training"]
        W["Model B Artifact<br/>random_forest_day22_composite_satisfaction.pkl"]

        T --> V
        U --> V
        V --> W
    end

    subgraph QUALITY["6. Testing and Continuous Integration"]
        X["Pytest Test Suite<br/>74 tests - 100% coverage"]
        Y["GitHub Repository"]
        Z["GitHub Actions CI<br/>Ubuntu - Python 3.13<br/>Install and run tests"]

        X --> Z
        Y --> Z
    end

    NOTE["Important: Satisfaction targets are engineered proxies or composite scores, not actual survey-based satisfaction measurements."]

    NOTE -.-> F
    NOTE -.-> I
    NOTE -.-> U

    W -.-> NOTE

    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef analytics fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef model fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef serving fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef quality fill:#f1f5f9,stroke:#64748b,color:#1e293b

    class A,B,C,D data
    class E,F,G,H analytics
    class I,J,K,L,M,T,U,V,W model
    class N,O,P,Q,R,S serving
    class X,Y,Z quality
```

