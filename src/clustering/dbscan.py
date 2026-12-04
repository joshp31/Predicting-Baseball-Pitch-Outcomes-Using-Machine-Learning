import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


data = pd.read_csv("data/gold/clustering_statcast_data.csv")

# Use a reproducible sample because DBSCAN can be computationally expensive on millions of pitches
sample_size = min(50_000, len(data))

data = data.sample(
    n=sample_size,
    random_state=42
).reset_index(drop=True)

feature_columns = [
    "release_speed",
    "release_spin_rate",
    "pfx_x_adjusted",
    "pfx_z",
    "spin_axis"
]

for column in feature_columns:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

# Spin axis is circular, so represent it with sine and cosine
angle_radians = np.deg2rad(data["spin_axis"])

data["spin_axis_sin"] = np.sin(angle_radians)
data["spin_axis_cos"] = np.cos(angle_radians)

features = [
    "release_speed",
    "release_spin_rate",
    "pfx_x_adjusted",
    "pfx_z",
    "spin_axis_sin",
    "spin_axis_cos"
]

# Remove missing and infinite values
data = data.replace([np.inf, -np.inf], np.nan)

data = data.dropna(
    subset=features + ["pitch_name", "pitch_category"]
).reset_index(drop=True)

X = data[features]

def create_dbscan_pipeline(eps, min_samples):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("dbscan", DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="euclidean",
            n_jobs=-1
        ))
    ])

results = []

def run_experiment(eps, min_samples, experiment_name):

    pipeline = create_dbscan_pipeline(
        eps=eps,
        min_samples=min_samples
    )

    # Assign each pitch to a cluster
    # DBSCAN uses -1 for noise points
    clusters = pipeline.fit_predict(X)

    data[f"{experiment_name}_cluster"] = clusters

    # Standardized features used by DBSCAN
    X_scaled = pipeline.named_steps["scaler"].transform(X)

    # Exclude noise points when calculating silhouette
    # Evaluate on up to 10,000 non-noise pitches
    non_noise_mask = clusters != -1
    non_noise_indices = np.flatnonzero(non_noise_mask)

    non_noise_clusters = clusters[non_noise_mask]
    unique_non_noise_clusters = np.unique(non_noise_clusters)

    silhouette = np.nan

    if (
        len(non_noise_indices) > 2
        and len(unique_non_noise_clusters) >= 2
    ):

        rng = np.random.default_rng(42)

        silhouette_indices = non_noise_indices

        if len(silhouette_indices) > 10_000:
            silhouette_indices = rng.choice(
                silhouette_indices,
                size=10_000,
                replace=False
            )

        sampled_labels = clusters[silhouette_indices]

        # Silhouette requires at least two labels and fewer labels than observations
        if (
            len(np.unique(sampled_labels)) >= 2
            and len(np.unique(sampled_labels))
            < len(sampled_labels)
        ):
            silhouette = silhouette_score(
                X_scaled[silhouette_indices],
                sampled_labels
            )

    # ARI and NMI include noise as label -1
    # This means noise assignments affect these metrics
    ari_pitch_name = adjusted_rand_score(
        data["pitch_name"],
        clusters
    )

    ari_category = adjusted_rand_score(
        data["pitch_category"],
        clusters
    )

    nmi_pitch_name = normalized_mutual_info_score(
        data["pitch_name"],
        clusters
    )

    nmi_category = normalized_mutual_info_score(
        data["pitch_category"],
        clusters
    )

    # Number of clusters excluding the noise label
    number_of_clusters = len(
        set(clusters) - {-1}
    )

    noise_count = int(np.sum(clusters == -1))
    noise_percentage = noise_count / len(data) * 100

    results.append({
        "experiment": experiment_name,
        "eps": eps,
        "min_samples": min_samples,
        "sample_size": len(data),
        "n_clusters": number_of_clusters,
        "noise_count": noise_count,
        "noise_percentage": round(noise_percentage, 2),
        "silhouette_score": silhouette,
        "ari_pitch_name": ari_pitch_name,
        "ari_pitch_category": ari_category,
        "nmi_pitch_name": nmi_pitch_name,
        "nmi_pitch_category": nmi_category
    })

    pitch_counts = pd.crosstab(
        data[f"{experiment_name}_cluster"],
        data["pitch_name"]
    )

    # Calculate percentages within each cluster
    pitch_percentages = (
        pitch_counts
        .div(pitch_counts.sum(axis=1), axis=0)
        .mul(100)
        .round(2)
    )

    pitch_percentages.index.name = "cluster"

    pitch_percentages.to_csv(
        f"results/clustering/dbscan/dbscan_{experiment_name}_pitch_percentages.csv"
    )

    if experiment_name == "eps08":

        # Broad categories for the first experiment
        matrix_counts = pd.crosstab(
            data[f"{experiment_name}_cluster"],
            data["pitch_category"]
        )

        expected_categories = [
            "Fastball",
            "Breaking Ball",
            "Offspeed"
        ]

        matrix_counts = matrix_counts.reindex(
            columns=expected_categories,
            fill_value=0
        )

    else:

        # Individual pitch names for the second experiment
        matrix_counts = pd.crosstab(
            data[f"{experiment_name}_cluster"],
            data["pitch_name"]
        )

    matrix_percentages = (
        matrix_counts
        .div(matrix_counts.sum(axis=1), axis=0)
        .mul(100)
        .fillna(0)
    )

    # Create the heatmap
    fig_width = max(
        8,
        len(matrix_percentages.columns) * 0.8
    )

    plt.figure(figsize=(fig_width, 6))

    plt.imshow(
        matrix_percentages.values,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0,
        vmax=100
    )

    plt.colorbar(label="Percentage within cluster")

    plt.xticks(
        range(len(matrix_percentages.columns)),
        matrix_percentages.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(matrix_percentages.index)),
        matrix_percentages.index
    )

    plt.xlabel(
        "Pitch category"
        if experiment_name == "eps08"
        else "Pitch name"
    )

    plt.ylabel("Cluster (-1 = noise)")
    plt.title(f"DBSCAN Clustering Matrix: {experiment_name}")

    plt.tight_layout()

    plt.savefig(
        f"results/clustering/dbscan/dbscan_{experiment_name}_clustering_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    plot_size = min(20_000, len(data))

    plot_data = data.sample(
        n=plot_size,
        random_state=42
    )

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        plot_data["pfx_x_adjusted"],
        plot_data["pfx_z"],
        c=plot_data[f"{experiment_name}_cluster"],
        cmap="tab20",
        s=5,
        alpha=0.5
    )

    plt.colorbar(scatter, label="Cluster (-1 = noise)")

    plt.xlabel("Adjusted Horizontal Movement")
    plt.ylabel("Vertical Movement")
    plt.title(f"DBSCAN Clusters: {experiment_name}")

    plt.tight_layout()

    plt.savefig(
        f"results/clustering/dbscan/dbscan_{experiment_name}_clusters.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

run_experiment(
    eps=0.8,
    min_samples=10,
    experiment_name="eps08"
)

run_experiment(
    eps=1.0,
    min_samples=10,
    experiment_name="eps10"
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/clustering/dbscan/dbscan_results.csv",
    index=False
)