import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import MiniBatchKMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


data = pd.read_csv("data/gold/clustering_statcast_data.csv")
data = data.reset_index(drop=True)

numeric_features = [
    "release_speed",
    "release_spin_rate",
    "pfx_x_adjusted",
    "pfx_z",
    "spin_axis"
]

for column in numeric_features:
    data[column] = pd.to_numeric(data[column], errors="coerce")

# Represent spin axis using sine and cosine so that 0 and 360 degrees represent the same direction
radians = np.deg2rad(data["spin_axis"])

data["spin_axis_sin"] = np.sin(radians)
data["spin_axis_cos"] = np.cos(radians)

features = [
    "release_speed",
    "release_spin_rate",
    "pfx_x_adjusted",
    "pfx_z",
    "spin_axis_sin",
    "spin_axis_cos"
]

# Remove missing and infinite feature values
valid_rows = (
    data[features]
    .replace([np.inf, -np.inf], np.nan)
    .notna()
    .all(axis=1)
)

data = data.loc[valid_rows].copy().reset_index(drop=True)

X = data[features]


def create_pipeline(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", MiniBatchKMeans(
            n_clusters=k,
            random_state=42,
            batch_size=4096,
            max_iter=100,
            n_init=3
        ))
    ])


def run_experiment(k, name):

    pipeline = create_pipeline(k)

    # Fit the pipeline and assign each pitch to a cluster
    clusters = pipeline.fit_predict(X)

    # Standardized features for evaluation
    X_scaled = pipeline.named_steps["scaler"].transform(X)

    # Evaluation metrics
    silhouette = silhouette_score(
        X_scaled,
        clusters,
        sample_size=min(10000, len(data)),
        random_state=42
    )

    metrics = {
        "experiment": name,
        "k": k,
        "silhouette_score": silhouette,
        "ARI_pitch_name": adjusted_rand_score(
            data["pitch_name"], clusters
        ),
        "NMI_pitch_name": normalized_mutual_info_score(
            data["pitch_name"], clusters
        ),
        "ARI_pitch_category": adjusted_rand_score(
            data["pitch_category"], clusters
        ),
        "NMI_pitch_category": normalized_mutual_info_score(
            data["pitch_category"], clusters
        ),
        "inertia": pipeline.named_steps["kmeans"].inertia_
    }

    # Save a CSV with pitch-name percentages within each cluster
    pitch_counts = pd.crosstab(
        pd.Series(clusters, name="cluster"),
        data["pitch_name"]
    )

    pitch_percentages = pitch_counts.div(
        pitch_counts.sum(axis=1),
        axis=0
    ) * 100

    pitch_percentages.index.name = "cluster"

    pitch_percentages.to_csv(
        f"results/clustering/kmeans/kmeans_{name}_pitch_percentages.csv",
        float_format="%.2f"
    )

    # Sample pitches to keep the scatter plot readable
    sample_indices = data.sample(
        n=min(20000, len(data)),
        random_state=42
    ).index

    plot_data = data.loc[sample_indices]
    plot_clusters = clusters[sample_indices]

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        plot_data["pfx_x_adjusted"],
        plot_data["pfx_z"],
        c=plot_clusters,
        cmap="turbo",
        alpha=0.5,
        s=8
    )

    plt.xlabel("Adjusted Horizontal Movement (feet)")
    plt.ylabel("Vertical Movement (feet)")
    plt.title(f"K-means Clusters: {name}")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()

    plt.savefig(
        f"results/clustering/kmeans/kmeans_{name}_clusters.png",
        dpi=300
    )
    plt.close()


    # For k=3, compare clusters with broad pitch categories
    # For the pitch-name experiment, compare clusters with the individual pitch names.
    if name == "k3":
        matrix_labels = data["pitch_category"]
        matrix_title = "Cluster Composition by Pitch Category"
        matrix_filename = "kmeans_k3_clustering_matrix.png"
    else:
        matrix_labels = data["pitch_name"]
        matrix_title = "Cluster Composition by Pitch Name"
        matrix_filename = "kmeans_pitch_names_clustering_matrix.png"

    matrix_counts = pd.crosstab(
        pd.Series(clusters, name="cluster"),
        matrix_labels
    )

    # Convert counts to percentages within each cluster
    matrix_percentages = matrix_counts.div(
        matrix_counts.sum(axis=1),
        axis=0
    ) * 100

    # Plot the matrix as a heatmap
    figure_width = max(8, len(matrix_percentages.columns) * 0.7)
    figure_height = max(5, len(matrix_percentages.index) * 0.45)

    plt.figure(figsize=(figure_width, figure_height))

    plt.imshow(
        matrix_percentages.values,
        aspect="auto",
        interpolation="nearest",
        vmin=0,
        vmax=100,
        cmap="viridis"
    )

    plt.xticks(
        range(len(matrix_percentages.columns)),
        matrix_percentages.columns,
        rotation=60,
        ha="right"
    )

    plt.yticks(
        range(len(matrix_percentages.index)),
        matrix_percentages.index
    )

    plt.xlabel("Original Pitch Label")
    plt.ylabel("K-means Cluster")
    plt.title(matrix_title)
    plt.colorbar(label="Percentage within Cluster")
    plt.tight_layout()

    plt.savefig(
        f"results/clustering/kmeans/{matrix_filename}",
        dpi=300
    )
    plt.close()

    return metrics

results_k3 = run_experiment(
    k=3,
    name="k3"
)

number_of_pitch_names = data["pitch_name"].nunique()

results_pitch_names = run_experiment(
    k=number_of_pitch_names,
    name="pitch_names"
)

metrics_summary = pd.DataFrame([
    results_k3,
    results_pitch_names
])

metrics_summary.to_csv(
    "results/clustering/kmeans/kmeans_results.csv",
    index=False
)