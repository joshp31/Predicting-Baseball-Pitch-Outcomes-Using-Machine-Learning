import pandas as pd
import matplotlib.pyplot as plt


# Load the gold dataset
data = pd.read_csv("data/gold/model_3_statcast_data.csv")

# Define the columns used in the analysis
matchup_column = "handedness_matchup"
pitch_type_column = "pitch_type"
analysis_column = "delta_run_exp_over_expected"

# Keep only valid matchup labels and pitch types
data = data[
    data[matchup_column].isin(["Straight", "Opposite"])
    & data[pitch_type_column].notna()
].copy()

# Convert the analysis column to numeric values
data[analysis_column] = pd.to_numeric(
    data[analysis_column],
    errors="coerce"
)

# Exclude rows without a valid analysis value
data = data.dropna(subset=[analysis_column])

# Get the pitch types present in the dataset
pitch_type_order = sorted(data[pitch_type_column].unique())

summary = (
    data.groupby([matchup_column, pitch_type_column])[analysis_column]
    .agg(
        pitch_count="count",
        mean="mean",
        median="median",
        std="std"
    )
)

# Apply a consistent order to the groups
group_order = [
    (matchup, pitch_type)
    for pitch_type in pitch_type_order
    for matchup in ["Straight", "Opposite"]
]

summary = summary.reindex(group_order)
summary.index.names = ["handedness_matchup", "pitch_type"]

summary.to_csv(
    "results/model_3/analysis/model_3_matchup_summary_statistics.csv"
)

mean_comparison = (
    data.groupby([matchup_column, pitch_type_column])[analysis_column]
    .mean()
    .unstack(matchup_column)
    .reindex(pitch_type_order)
)

# Calculate the difference for each pitch type
difference_summary = pd.DataFrame({
    "pitch_type": mean_comparison.index,
    "straight_mean": mean_comparison["Straight"].values,
    "opposite_mean": mean_comparison["Opposite"].values,
    "straight_minus_opposite": (
        mean_comparison["Straight"] - mean_comparison["Opposite"]
    ).values
})

difference_summary.to_csv(
    "results/model_3/analysis/model_3_matchup_mean_differences.csv",
    index=False
)

plot_data = (
    data.groupby([matchup_column, pitch_type_column])[analysis_column]
    .mean()
    .reindex(group_order)
)

plot_data.index = [
    f"{matchup}\n{pitch_type}"
    for matchup, pitch_type in plot_data.index
]

ax = plot_data.plot(
    kind="bar",
    figsize=(max(12, len(pitch_type_order) * 1.5), 6),
    width=0.7
)

# Add a reference line at zero
ax.axhline(y=0, linestyle="--", linewidth=1)

ax.set_title(
    "Adjusted Delta Run Expectancy by Pitch Type and Matchup"
)
ax.set_xlabel("Handedness matchup and pitch type")
ax.set_ylabel("Mean adjusted delta run expectancy")
ax.tick_params(axis="x", rotation=45)

plt.tight_layout()

plt.savefig(
    "results/model_3/analysis/model_3_matchup_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()