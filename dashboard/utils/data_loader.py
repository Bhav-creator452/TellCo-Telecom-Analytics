
from pathlib import Path

import pandas as pd
import streamlit as st


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_DIR = PROJECT_ROOT / "data" / "features"


@st.cache_data
def load_customer_features():
    """Load customer engagement features."""
    file_path = FEATURES_DIR / "customer_features.parquet"

    return pd.read_parquet(file_path)


@st.cache_data
def load_experience_features():
    """Load customer network experience features."""
    file_path = FEATURES_DIR / "customer_experience_features.parquet"

    return pd.read_parquet(file_path)


@st.cache_data
def load_experience_segments():
    """Load customer experience cluster assignments."""
    file_path = FEATURES_DIR / "customer_experience_segments.parquet"

    return pd.read_parquet(file_path)


@st.cache_data
def load_satisfaction_proxy():
    """Load customer satisfaction proxy features."""
    file_path = FEATURES_DIR / "customer_satisfaction_proxy.parquet"

    return pd.read_parquet(file_path)
