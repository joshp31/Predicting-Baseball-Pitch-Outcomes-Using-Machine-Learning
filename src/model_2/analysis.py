import pandas as pd
import matplotlib.pyplot as plt


# Load the gold dataset
data = pd.read_csv("data/gold/model_2_statcast_data.csv")

# Define the columns used in the analysis
matchup_column = "handedness_matchup"
category_column = "pitch_category"
analysis_column = "delta_run_exp_over_expected"

# Define the desired group order
group_order = [
    ("Straight", "Fastball"),
    ("Opposite", "Fastball"),
    ("Straight", "Breaking"),
    ("Opposite", "Breaking"),
    ("Straight", "Offspeed"),
    ("Opposite", "Offspeed")
]

# Keep only valid matchup labels and pitch categories
data = data[
    data[matchup_column].isin(["Straight", "Opposite"])
    & data[category_column].isin(["Fastball", "Breaking", "Offspeed"])
].copy()

# Convert the analysis column to numeric values
data[analysis_column] = pd.to_numeric(
    data[analysis_column],
    errors="coerce"
)

# Exclude rows without a valid analysis value
data = data.dropna(subset=[analysis_column])


summary = (
    data.groupby([matchup_column, category_column])[analysis_column]
    .agg(
        pitch_count="count",
        mean="mean",
        median="median",
        std="std"
    )
)

# Apply the desired group order
summary = summary.reindex(group_order)
summary.index.names = ["handedness_matchup", "pitch_category"]

summary.to_csv(
    "results/model_2/analysis/model_2_matchup_summary_statistics.csv"
)


mean_comparison = (
    data.groupby([matchup_column, category_column])[analysis_column]
    .mean()
    .unstack(matchup_column)
    .reindex(["Fastball", "Breaking", "Offspeed"])
)

# Calculate the difference for each pitch category
difference_summary = pd.DataFrame({
    "pitch_category": mean_comparison.index,
    "straight_mean": mean_comparison["Straight"].values,
    "opposite_mean": mean_comparison["Opposite"].values,
    "straight_minus_opposite": (
        mean_comparison["Straight"] - mean_comparison["Opposite"]
    ).values
})

difference_summary.to_csv(
    "results/model_2/analysis/model_2_matchup_mean_differences.csv",
    index=False
)


plot_data = (
    data.groupby([matchup_column, category_column])[analysis_column]
    .mean()
    .reindex(group_order)
)

plot_data.index = [
    f"{matchup}\n{category}"
    for matchup, category in plot_data.index
]

ax = plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.7
)

# Add a reference line at zero
ax.axhline(y=0, linestyle="--", linewidth=1)

ax.set_title(
    "Adjusted Delta Run Expectancy by Pitch Category and Matchup"
)
ax.set_xlabel("Handedness matchup and pitch category")
ax.set_ylabel("Mean adjusted delta run expectancy")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()

plt.savefig(
    "results/model_2/analysis/model_2_matchup_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()