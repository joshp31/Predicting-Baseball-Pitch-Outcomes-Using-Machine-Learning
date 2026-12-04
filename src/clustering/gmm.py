import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


data = pd.read_csv("data/gold/clustering_statcast_data.csv")

# Use the same reproducible sample for both experiments
# GMM can be computationally expensive on millions of rows
sample_size = min(100_000, len(data))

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
    data[column] = pd.to_numeric(data[column], errors="coerce")

# Spin axis is circular, so represent it using sine and cosine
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

# Remove rows with missing or infinite feature values
data = data.replace([np.inf, -np.inf], np.nan)

data = data.dropna(
    subset=features + ["pitch_name", "pitch_category"]
).reset_index(drop=True)

X = data[features]

def create_gmm_pipeline(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gmm", GaussianMixture(
            n_components=k,
            covariance_type="diag",
            random_state=42,
            n_init=1,
            max_iter=100,
            reg_covar=1e-6
        ))
    ])

results = []

def run_experiment(k, experiment_name):

    pipeline = create_gmm_pipeline(k)

    # Fit GMM and assign each pitch to its most likely cluster
    clusters = pipeline.fit_predict(X)
    data[f"{experiment_name}_cluster"] = clusters

    # Get the standardized features for GMM-specific metrics
    X_scaled = pipeline.named_steps["scaler"].transform(X)
    gmm = pipeline.named_steps["gmm"]

    silhouette_sample_size = min(10_000, len(data))

    silhouette = silhouette_score(
        X_scaled,
        clusters,
        sample_size=silhouette_sample_size,
        random_state=42
    )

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

    bic = gmm.bic(X_scaled)
    aic = gmm.aic(X_scaled)

    results.append({
        "experiment": experiment_name,
        "n_clusters": k,
        "sample_size": len(data),
        "silhouette_score": silhouette,
        "ari_pitch_name": ari_pitch_name,
        "ari_pitch_category": ari_category,
        "nmi_pitch_name": nmi_pitch_name,
        "nmi_pitch_category": nmi_category,
        "bic": bic,
        "aic": aic,
        "converged": gmm.converged_,
        "iterations": gmm.n_iter_
    })

    pitch_counts = pd.crosstab(
        data[f"{experiment_name}_cluster"],
        data["pitch_name"]
    )

    # Each row sums to approximately 100%
    pitch_percentages = (
        pitch_counts
        .div(pitch_counts.sum(axis=1), axis=0)
        .mul(100)
        .round(2)
    )

    pitch_percentages.index.name = "cluster"

    pitch_percentages.to_csv(
        f"results/clustering/gmm/gmm_{experiment_name}_pitch_percentages.csv"
    )

    if experiment_name == "k3":

        # Broad pitch categories for the 3-cluster experiment
        matrix_counts = pd.crosstab(
            data[f"{experiment_name}_cluster"],
            data["pitch_category"]
        )

        # Ensure all expected categories are represented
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

        # Individual pitch names for the pitch-name experiment
        matrix_counts = pd.crosstab(
            data[f"{experiment_name}_cluster"],
            data["pitch_name"]
        )

    matrix_percentages = (
        matrix_counts
        .div(matrix_counts.sum(axis=1), axis=0)
        .mul(100)
    )

    matrix_percentages = matrix_percentages.fillna(0)

    # Save heatmap
    fig_width = max(8, len(matrix_percentages.columns) * 0.8)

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

    plt.xlabel("Pitch category" if experiment_name == "k3"
               else "Pitch name")
    plt.ylabel("Cluster")
    plt.title(f"GMM Clustering Matrix: {experiment_name}")

    plt.tight_layout()

    plt.savefig(
        f"results/clustering/gmm/gmm_{experiment_name}_clustering_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Use a smaller random subset for a readable scatter plot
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

    plt.colorbar(scatter, label="Cluster")
    plt.xlabel("Adjusted Horizontal Movement")
    plt.ylabel("Vertical Movement")
    plt.title(f"GMM Clusters: {experiment_name}")
    plt.tight_layout()

    plt.savefig(
        f"results/clustering/gmm/gmm_{experiment_name}_clusters.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

run_experiment(
    k=3,
    experiment_name="k3"
)

number_of_pitch_names = data["pitch_name"].nunique()

run_experiment(
    k=number_of_pitch_names,
    experiment_name="pitch_names"
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/clustering/gmm/gmm_results.csv",
    index=False
)