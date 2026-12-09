import streamlit as st
import plotly.express as px
import pandas as pd

from utils.data_loader import (
    load_customer_features,
    load_experience_features,
    load_experience_segments,
    load_satisfaction_proxy
)


st.set_page_config(
    page_title="TellCo User Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load engagement dataset
engagement_df = load_customer_features()

# Sidebar
st.sidebar.title("📡 TellCo Analytics")
st.sidebar.caption("Telecommunication User Analytics")
st.sidebar.markdown(
    """
    **Project:** User Analytics in the
    Telecommunication Industry

    **Objective:** Understand customer
    engagement, network experience,
    and satisfaction indicators.
    """
)
st.sidebar.divider()

st.sidebar.info(
    "Explore customer overview, engagement, "
    "network experience, and satisfaction proxy."
)

# Main dashboard
st.title("📡 TellCo User Analytics Dashboard")


st.sidebar.title("Navigation")

selected_section = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Engagement",
        "Experience",
        "Satisfaction"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### About This Project")

st.sidebar.caption(
    "Developed as part of the NextHikes "
    "Data Science Internship."
)

st.sidebar.caption(
    "Tools: Python, Pandas, Plotly, Streamlit "
    "and Machine Learning."
)

if selected_section == "Overview":

    st.markdown(
    "### Welcome to the TellCo Analytics Platform"
)

    st.write(
    "Explore telecom customer behaviour, "
    "usage patterns, and network performance."
)

    st.divider()

# KPI calculations
    total_customers = engagement_df["MSISDN/Number"].nunique()

    avg_sessions = engagement_df["session_frequency"].mean()

    avg_data_volume = engagement_df["total_data_volume_gb"].mean()

    total_data_volume = engagement_df["total_data_volume_gb"].sum()

# KPI cards
    st.subheader("Customer Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
    "Total Customers",
    f"{total_customers:,}"
)

    col2.metric(
    "Average Sessions",
    f"{avg_sessions:.2f}"
)

    col3.metric(
    "Average Data Volume",
    f"{avg_data_volume:.2f} GB"
)

    col4.metric(
    "Total Data Volume",
    f"{total_data_volume:,.2f} GB"
)

    st.divider()

# Dataset preview
    st.subheader("Customer Feature Preview")

    st.dataframe(
        engagement_df.head(10),
        width="stretch"
)

    st.caption(
    "Source: Processed customer engagement feature dataset."
)

    st.divider()

    st.subheader("Customer Session Frequency Distribution")

    # Count customers by session frequency
    session_distribution = (
        engagement_df["session_frequency"]
        .value_counts()
        .sort_index()
        .reset_index()
)

    session_distribution.columns = [
    "Session Frequency",
    "Customer Count"
]

# Interactive bar chart
    fig = px.bar(
        session_distribution,
        x="Session Frequency",
        y="Customer Count",
        title="Number of Customers by Session Frequency",
        labels={
        "Session Frequency": "Number of Sessions",
        "Customer Count": "Number of Customers"
    },
        hover_data={"Customer Count": ":,"}
)

    fig.update_layout(
        xaxis_title="Number of Sessions",
        yaxis_title="Number of Customers",
        template="plotly_white"
)

    st.plotly_chart(
        fig,
        width="stretch"
)

elif selected_section == "Engagement":

    st.divider()

    st.subheader("Application Usage Distribution")

    application_columns = [
    "Social Media_application_mix_percentage",
    "Google_application_mix_percentage",
    "Email_application_mix_percentage",
    "Youtube_application_mix_percentage",
    "Netflix_application_mix_percentage",
    "Gaming_application_mix_percentage",
    "Other_application_mix_percentage"
]

# Calculate average application mix
    application_usage = (
    engagement_df[application_columns]
    .mean()
    .reset_index()
    )

    application_usage.columns = [
    "Application",
    "Average Usage Percentage"
    ]

# Clean application names
    application_usage["Application"] = (
    application_usage["Application"]
    .str.replace("_application_mix_percentage", "", regex=False)
    .str.title()
    )

# Sort applications
    application_usage = application_usage.sort_values(
    "Average Usage Percentage",
    ascending=True
    )

# Interactive horizontal bar chart
    fig_app = px.bar(
    application_usage,
    x="Average Usage Percentage",
    y="Application",
    orientation="h",
    title="Average Application Usage Mix",
    labels={
        "Average Usage Percentage": "Average Usage (%)",
        "Application": "Application"
    },
    text_auto=".2f"
    )

    fig_app.update_layout(
        template="plotly_white",
        yaxis_title="Application",
        xaxis_title="Average Usage (%)"
    )

    st.plotly_chart(
    fig_app,
    width="stretch"
    )


    engagement_df = load_customer_features()


    # Calculate engagement scores using Day 7 methodology

    engagement_df["session_frequency_score"] = (
            engagement_df["session_frequency"].rank(pct=True) * 100
    )

    engagement_df["data_volume_score"] = (
            engagement_df["total_data_volume_gb"].rank(pct=True) * 100
    )

    engagement_df["engagement_score"] = (
        engagement_df[
            ["session_frequency_score", "data_volume_score"]
        ].mean(axis=1)
    )


    st.divider()

    st.subheader("Customer Engagement Segments")

# Divide customers into four relative engagement groups
    engagement_df["engagement_segment"] = pd.qcut(
        engagement_df["engagement_score"],
        q=4,
        labels=["Low", "Medium", "High", "Very High"]
    )

# Count customers in each segment
    engagement_distribution = (
        engagement_df["engagement_segment"]
        .value_counts()
        .reindex(["Low", "Medium", "High", "Very High"])
        .reset_index()
    )

    engagement_distribution.columns = [
        "Engagement Segment",
        "Customer Count"
    ]

    # Donut chart
    fig_engagement = px.pie(
        engagement_distribution,
        names="Engagement Segment",
        values="Customer Count",
        hole=0.45,
        title="Customer Engagement Distribution"
    )

    fig_engagement.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    fig_engagement.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig_engagement,
        width="stretch"
    )

elif selected_section == "Experience":
    st.divider()
    
    st.markdown(
    "Explore customer network performance through "
    "throughput, latency, and experience clusters."
)

    experience_df = load_experience_features()

    st.subheader("Network Throughput Analysis")

    # Calculate median throughput
    throughput_data = pd.DataFrame({
        "Metric": [
            "Download Throughput",
            "Upload Throughput"
        ],
        "Median Throughput (kbps)": [
            experience_df["median_dl_throughput"].median(),
            experience_df["median_ul_throughput"].median()
        ]
    })

    fig_throughput = px.bar(
        throughput_data,
        x="Metric",
        y="Median Throughput (kbps)",
        color="Metric",
        title="Median Download vs Upload Throughput",
        text_auto=".2f"
    )

    fig_throughput.update_layout(
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(
        fig_throughput,
        width="stretch"
    )

    st.divider()
    st.subheader("Network Latency Analysis")

    rtt_data = pd.DataFrame({
        "Metric": ["Download RTT", "Upload RTT"],
        "Median RTT (ms)": [
            experience_df["median_dl_rtt"].median(),
            experience_df["median_ul_rtt"].median()
        ]
    })

    fig_rtt = px.bar(
        rtt_data,
        x="Metric",
        y="Median RTT (ms)",
        color="Metric",
        title="Median Download vs Upload RTT",
        text_auto=".2f"
    )

    fig_rtt.update_layout(
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(fig_rtt, width="stretch")

    st.divider()
    st.subheader("Customer Experience Segments")

    cluster_data = load_experience_segments()

    cluster_counts = (
        cluster_data["experience_cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = ["Cluster", "Customer Count"]

    fig_cluster = px.pie(
        cluster_counts,
        names="Cluster",
        values="Customer Count",
        title="Distribution of Customers Across Experience Clusters",
        hole=0.45
    )

    fig_cluster.update_layout(template="plotly_white")

    st.plotly_chart(fig_cluster, width="stretch")


    st.subheader("Experience Cluster Summary")

    cluster_summary = (
        cluster_data["experience_cluster"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Customer Count")
)

    cluster_summary["Customer Percentage"] = (
        cluster_summary["Customer Count"]
        / cluster_summary["Customer Count"].sum()
        * 100
    ).round(2)

    st.dataframe(
        cluster_summary,
        width="stretch",
        hide_index=True
)

elif selected_section == "Satisfaction":
    st.divider()
    st.subheader("Customer Satisfaction Proxy")

    satisfaction_df = load_satisfaction_proxy()

    satisfaction_counts = (
        satisfaction_df["satisfaction_segment"]
        .value_counts()
        .reindex(["Low", "Medium", "High"])
        .reset_index()
)

    satisfaction_counts.columns = [
        "Satisfaction Segment",
        "Customer Count"
    ]

    fig_satisfaction = px.pie(
        satisfaction_counts,
        names="Satisfaction Segment",
        values="Customer Count",
        title="Distribution of Exploratory Satisfaction Proxy",
        hole=0.45
)

    fig_satisfaction.update_layout(template="plotly_white")

    st.plotly_chart(fig_satisfaction, width="stretch")


    st.subheader("Satisfaction Segment Summary")

    segment_summary = (
        satisfaction_df["satisfaction_segment"]
        .value_counts()
        .reindex(["Low", "Medium", "High"])
        .rename_axis("Segment")
        .reset_index(name="Customer Count")
)

    segment_summary["Customer Percentage"] = (
        segment_summary["Customer Count"]
        / segment_summary["Customer Count"].sum()
        * 100
    ).round(2)

    st.dataframe(
        segment_summary,
        width="stretch",
        hide_index=True
    )
