import pandas as pd
import matplotlib.pyplot as plt

# Load the gold dataset
data = pd.read_csv("data/gold/model_1_statcast_data.csv")

# Define the columns used in the analysis
matchup_column = "handedness_matchup"
analysis_column = "delta_run_exp_above_average_situation_minus_group"

# Keep only valid matchup labels
data = data[
    data[matchup_column].isin(["Straight", "Opposite"])
].copy()

# Convert the analysis column to numeric values
data[analysis_column] = pd.to_numeric(
    data[analysis_column],
    errors="coerce"
)

# Exclude pitches without a valid comparison against the opposite matchup
data = data.dropna(subset=[analysis_column])

summary = (
    data.groupby(matchup_column)[analysis_column]
    .agg(
        pitch_count="count",
        mean="mean",
        median="median",
        std="std"
    )
    .reindex(["Straight", "Opposite"])
)

summary.to_csv(
    "results/model_1/analysis/model_1_matchup_summary_statistics.csv"
)

mean_comparison = (
    data.groupby(matchup_column)[analysis_column]
    .mean()
    .reindex(["Straight", "Opposite"])
)

# Calculate the difference: Straight minus Opposite
straight_mean = mean_comparison.loc["Straight"]
opposite_mean = mean_comparison.loc["Opposite"]
difference = straight_mean - opposite_mean

difference_summary = pd.DataFrame({
    "measure": [analysis_column],
    "straight_mean": [straight_mean],
    "opposite_mean": [opposite_mean],
    "straight_minus_opposite": [difference]
})

difference_summary.to_csv(
    "results/model_1/analysis/model_1_matchup_mean_differences.csv",
    index=False
)

ax = mean_comparison.plot(
    kind="bar",
    figsize=(8, 6),
    width=0.6
)

# Add a reference line at zero
ax.axhline(y=0, linestyle="--", linewidth=1)

ax.set_title(
    "Delta Run Expectancy Relative to the Opposite Matchup"
)
ax.set_xlabel("Handedness matchup")
ax.set_ylabel("Mean adjusted delta run expectancy")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()

plt.savefig(
    "results/model_1/analysis/model_1_matchup_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()