import pandas as pd
import matplotlib.pyplot as plt


# Load the gold dataset
data = pd.read_csv("data/gold/model_4_statcast_data.csv")

# Define the columns used in the analysis
matchup_column = "handedness_matchup"
category_column = "pitch_category"
previous_category_column = "previous_pitch_category"
analysis_column = "delta_run_exp_over_expected"

# Define the desired pitch category order
pitch_category_order = [
    "Fastball",
    "Breaking",
    "Offspeed"
]

# Define all nine pitch sequences
sequence_order = [
    ("Fastball", "Fastball"),
    ("Fastball", "Breaking"),
    ("Fastball", "Offspeed"),
    ("Breaking", "Fastball"),
    ("Breaking", "Breaking"),
    ("Breaking", "Offspeed"),
    ("Offspeed", "Fastball"),
    ("Offspeed", "Breaking"),
    ("Offspeed", "Offspeed")
]

# Define the desired group order, including handedness matchup
group_order = [
    (matchup, current, previous)
    for current, previous in sequence_order
    for matchup in ["Straight", "Opposite"]
]

# Keep only valid matchup labels and pitch sequences
data = data[
    data[matchup_column].isin(["Straight", "Opposite"])
    & data[category_column].isin(pitch_category_order)
    & data[previous_category_column].isin(pitch_category_order)
].copy()

# Convert the analysis column to numeric values
data[analysis_column] = pd.to_numeric(
    data[analysis_column],
    errors="coerce"
)

# Exclude rows without a valid analysis value
data = data.dropna(subset=[analysis_column])


# Calculate summary statistics for each pitch sequence and matchup
summary = (
    data.groupby([
        matchup_column,
        category_column,
        previous_category_column
    ])[analysis_column]
    .agg(
        pitch_count="count",
        mean="mean",
        median="median",
        std="std"
    )
)

# Apply the desired group order
summary = summary.reindex(group_order)
summary.index.names = [
    "handedness_matchup",
    "pitch_category",
    "previous_pitch_category"
]

summary.to_csv(
    "results/model_4/analysis/model_4_matchup_summary_statistics.csv"
)

# Calculate the mean outcome for each pitch sequence and matchup
mean_comparison = (
    data.groupby([
        category_column,
        previous_category_column,
        matchup_column
    ])[analysis_column]
    .mean()
    .unstack(matchup_column)
)

# Apply the desired pitch sequence order
mean_comparison = mean_comparison.reindex(sequence_order)

# Calculate the difference between handedness matchups
difference_summary = pd.DataFrame({
    "pitch_category": [
        current for current, previous in mean_comparison.index
    ],
    "previous_pitch_category": [
        previous for current, previous in mean_comparison.index
    ],
    "straight_mean": mean_comparison["Straight"].values,
    "opposite_mean": mean_comparison["Opposite"].values,
    "straight_minus_opposite": (
        mean_comparison["Straight"] - mean_comparison["Opposite"]
    ).values
})

difference_summary.to_csv(
    "results/model_4/analysis/model_4_matchup_mean_differences.csv",
    index=False
)

# Calculate mean adjusted delta run expectancy for each sequence and matchup
plot_data = (
    data.groupby([
        matchup_column,
        category_column,
        previous_category_column
    ])[analysis_column]
    .mean()
    .reindex(group_order)
)

# Create labels showing the matchup and pitch sequence
plot_data.index = [
    f"{matchup}\n{previous} → {current}"
    for matchup, current, previous in plot_data.index
]

ax = plot_data.plot(
    kind="bar",
    figsize=(16, 8),
    width=0.7
)

# Add a reference line at zero
ax.axhline(y=0, linestyle="--", linewidth=1)

ax.set_title(
    "Adjusted Delta Run Expectancy by Pitch Sequence and Matchup"
)
ax.set_xlabel("Handedness matchup and pitch sequence")
ax.set_ylabel("Mean adjusted delta run expectancy")

ax.tick_params(axis="x", rotation=30, labelsize=9)
plt.xticks(ha="right")

plt.tight_layout()

plt.savefig(
    "results/model_4/analysis/model_4_matchup_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()