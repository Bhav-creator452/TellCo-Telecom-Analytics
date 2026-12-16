
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Create output directories
# --------------------------------------------------

tables_dir = Path("reports/tables")
figures_dir = Path("reports/figures")

tables_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. K-selection results
# --------------------------------------------------

k_results = pd.DataFrame({
    "k": [2, 3, 4, 5, 6, 7, 8],
    "inertia": [
        79337.09, 53392.53, 28451.60,
        21145.86, 16536.46, 12126.64, 10239.09
    ],
    "silhouette_score": [
        0.6440, 0.6163, 0.5900, 0.5844,
        0.5589, 0.5710, 0.5637
    ]
})

k_results.to_csv(
    tables_dir / "engagement_k_selection.csv",
    index=False
)

# Elbow plot
plt.figure(figsize=(9, 5))
plt.plot(
    k_results["k"],
    k_results["inertia"],
    marker="o"
)
plt.axvline(3, linestyle="--", label="Selected K = 3")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.title("Engagement Clustering - Elbow Method")
plt.xticks(k_results["k"])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(
    figures_dir / "engagement_elbow_method.png",
    dpi=300
)
plt.show()
plt.close()

# Silhouette plot
plt.figure(figsize=(9, 5))
plt.plot(
    k_results["k"],
    k_results["silhouette_score"],
    marker="o"
)
plt.axvline(3, linestyle="--", label="Selected K = 3")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Engagement Clustering - Silhouette Analysis")
plt.xticks(k_results["k"])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(
    figures_dir / "engagement_silhouette_scores.png",
    dpi=300
)
plt.show()
plt.close()

# --------------------------------------------------
# 3. Load customer features and existing segments
# --------------------------------------------------

features = pd.read_parquet(
    "data/features/customer_features.parquet"
)

segments = pd.read_parquet(
    "data/features/customer_engagement_segments.parquet"
)

engagement_df = features.merge(
    segments[["MSISDN/Number", "engagement_segment"]],
    on="MSISDN/Number",
    how="inner",
    validate="one_to_one"
)

assert len(engagement_df) == 106856
assert engagement_df["engagement_segment"].notna().all()

metrics = [
    "session_frequency",
    "total_session_duration_ms",
    "total_data_volume_gb"
]

assert all(col in engagement_df.columns for col in metrics)
assert not engagement_df[metrics].isna().any().any()

# --------------------------------------------------
# 4. Cluster minimum, maximum, mean and total
# --------------------------------------------------

cluster_stats = (
    engagement_df.groupby("engagement_segment")[metrics]
    .agg(["min", "max", "mean", "sum"])
)

cluster_stats.columns = [
    f"{metric}_{stat}"
    for metric, stat in cluster_stats.columns
]

cluster_stats = cluster_stats.reindex(
    ["Low", "Medium", "High"]
)

cluster_stats.to_csv(
    tables_dir / "engagement_cluster_statistics.csv"
)


# --------------------------------------------------
# 5. Top 10 customers for each engagement metric
# --------------------------------------------------

top_customers = []

for metric in metrics:

    top_10 = (
        engagement_df[
            ["MSISDN/Number", "engagement_segment", metric]
        ]
        .nlargest(10, metric)
        .copy()
    )

    top_10 = top_10.rename(columns={metric: "metric_value"})

    top_10.insert(0, "metric", metric)
    top_10.insert(1, "rank", range(1, 11))

    top_customers.append(top_10)

top_customers_df = pd.concat(
    top_customers,
    ignore_index=True
)

top_customers_df.to_csv(
    tables_dir / "top_10_customers_by_engagement_metric.csv",
    index=False
)

# --------------------------------------------------
# 6. Validation
# --------------------------------------------------

print("\nTop customers shape:", top_customers_df.shape)

print("\nTop customers per metric:")
print(top_customers_df.groupby("metric").size())

print("\nMissing values:")
print(top_customers_df.isna().sum())

print("\nOutput files:")
for path in [
    tables_dir / "engagement_k_selection.csv",
    tables_dir / "engagement_cluster_statistics.csv",
    tables_dir / "top_10_customers_by_engagement_metric.csv",
    figures_dir / "engagement_elbow_method.png",
    figures_dir / "engagement_silhouette_scores.png"
]:
    print(path, "| Exists:", path.exists())

assert top_customers_df.shape == (30, 5)
assert top_customers_df.groupby("metric").size().eq(10).all()
assert not top_customers_df.isna().any().any()

print("\nAll engagement report validations passed.")

# --------------------------------------------------
# 6. Validation
# --------------------------------------------------

print("K-selection table:")
print(k_results)

print("\nCluster statistics:")
print(cluster_stats)

print("\nTop customers shape:", top_customers_df.shape)

print("\nTop customers per metric:")
print(top_customers_df.groupby("metric").size())

print("\nMissing values:")
print(top_customers_df.isna().sum())

print("\nOutput files:")
for path in [
    tables_dir / "engagement_k_selection.csv",
    tables_dir / "engagement_cluster_statistics.csv",
    tables_dir / "top_10_customers_by_engagement_metric.csv",
    figures_dir / "engagement_elbow_method.png",
    figures_dir / "engagement_silhouette_scores.png"
]:
    print(path, "| Exists:", path.exists())

assert top_customers_df.shape == (30, 5)
assert top_customers_df.groupby("metric").size().eq(10).all()
assert not top_customers_df.isna().any().any()

print("\nAll engagement report validations passed.")
