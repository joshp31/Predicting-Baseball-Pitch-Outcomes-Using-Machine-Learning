import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Load Model 5 gold data
data = pd.read_csv("data/gold/model_5_statcast_data.csv")

# Column names
matchup_column = "handedness_matchup"
pitch_column = "pitch_type"
previous_pitch_column = "previous_pitch_type"
target_column = "delta_run_exp_over_expected"

# Pitch categories used to separate the visuals
# Individual pitch types are still displayed within each category
pitch_categories = {
    "Fastball": [
        "4-Seam Fastball",
        "Sinker",
        "Cutter"
    ],
    "Breaking": [
        "Slider",
        "Sweeper",
        "Curveball",
        "Knuckle Curve",
        "Slurve",
        "Screwball"
    ],
    "Offspeed": [
        "Changeup",
        "Splitter",
        "Eephus",
        "Knuckleball"
    ]
}

# Calculate summary statistics for each current pitch, previous pitch, and handedness matchup combination
summary_statistics = (
    data.groupby(
        [matchup_column, pitch_column, previous_pitch_column]
    )[target_column]
    .agg(
        pitch_count="count",
        mean="mean",
        median="median",
        std="std"
    )
    .reset_index()
)

# Save summary statistics
summary_statistics.to_csv(
    "results/model_5/analysis/model_5_matchup_summary_statistics.csv",
    index=False
)

# Calculate the average delta run expectancy over expected for each pitch sequence and handedness matchup
mean_comparison = (
    data.groupby(
        [pitch_column, previous_pitch_column, matchup_column]
    )[target_column]
    .mean()
    .unstack(matchup_column)
    .reset_index()
)

# Rename columns for clarity
mean_comparison = mean_comparison.rename(
    columns={
        "Straight": "straight_mean",
        "Opposite": "opposite_mean"
    }
)

# Calculate the difference between Straight and Opposite
mean_comparison["straight_minus_opposite"] = (
    mean_comparison["straight_mean"]
    - mean_comparison["opposite_mean"]
)

# Keep the requested columns and save
mean_differences = mean_comparison[
    [
        pitch_column,
        previous_pitch_column,
        "straight_mean",
        "opposite_mean",
        "straight_minus_opposite"
    ]
]

mean_differences.to_csv(
    "results/model_5/analysis/model_5_matchup_mean_differences.csv",
    index=False
)

# Minimum number of total occurrences for a sequence
# The count includes both Straight and Opposite matchups
minimum_pitch_count = 1000

# Count occurrences of each current and previous pitch combination
sequence_counts = (
    data.groupby([pitch_column, previous_pitch_column])
    .size()
)

# Keep sequences meeting the minimum occurrence threshold
valid_sequences = sequence_counts[
    sequence_counts >= minimum_pitch_count
].index

# Calculate mean delta run expectancy over expected for each matchup and pitch sequence
plot_data = (
    data.groupby(
        [matchup_column, pitch_column, previous_pitch_column]
    )[target_column]
    .mean()
    .reset_index()
)

# Keep only sequences that meet the occurrence threshold
plot_data = plot_data[
    plot_data.apply(
        lambda row: (
            row[pitch_column],
            row[previous_pitch_column]
        ) in valid_sequences,
        axis=1
    )
].copy()

# Establish a consistent order for the individual pitch types
pitch_type_order = sorted(data[pitch_column].dropna().unique())

# Determine the observed pitch sequences
sequence_order = [
    (current, previous)
    for current in pitch_type_order
    for previous in pitch_type_order
    if (
        (data[pitch_column] == current)
        & (data[previous_pitch_column] == previous)
    ).any()
]

# Create one chart for each current pitch category
for category, current_pitch_types in pitch_categories.items():

    # Keep sequences where the current pitch belongs to this category
    category_sequences = [
        (current, previous)
        for current, previous in sequence_order
        if (
            current in current_pitch_types
            and (current, previous) in valid_sequences
        )
    ]

    # Skip categories without qualifying sequences
    if len(category_sequences) == 0:
        continue

    # Create a table with one row per pitch sequence and separate columns for Straight and Opposite matchups
    category_data = plot_data[
        plot_data[pitch_column].isin(current_pitch_types)
    ]

    chart_data = category_data.pivot_table(
        index=[pitch_column, previous_pitch_column],
        columns=matchup_column,
        values=target_column,
        aggfunc="mean"
    )

    # Arrange rows in the desired sequence order
    chart_data = chart_data.reindex(category_sequences)

    # Make sure both matchup columns exist
    for matchup in ["Straight", "Opposite"]:
        if matchup not in chart_data.columns:
            chart_data[matchup] = np.nan

    # Keep only the two matchup columns in a consistent order
    chart_data = chart_data[["Straight", "Opposite"]]

    # Create readable labels with the previous pitch on the first line
    # and the current pitch on the second line
    labels = [
        f"{previous}\n→ {current}"
        for current, previous in category_sequences
    ]

    # Set figure height based on the number of sequences
    # Increased height gives each sequence more vertical space
    figure_height = max(6, len(category_sequences) * 0.9 + 1.5)

    fig, ax = plt.subplots(
        figsize=(13, figure_height)
    )

    # Set up horizontal grouped bars
    positions = np.arange(len(category_sequences))
    bar_height = 0.35

    # Straight matchup bars
    ax.barh(
        positions - bar_height / 2,
        chart_data["Straight"],
        height=bar_height,
        label="Straight"
    )

    # Opposite matchup bars
    ax.barh(
        positions + bar_height / 2,
        chart_data["Opposite"],
        height=bar_height,
        label="Opposite"
    )

    # Add a reference line at zero
    ax.axvline(
        x=0,
        color="black",
        linewidth=0.8
    )

    # Set pitch sequence labels
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9)

    # Put the first sequence at the top
    ax.invert_yaxis()

    # Add chart labels and title
    ax.set_title(
        f"Model 5: {category} Pitch Sequence Comparison",
        fontsize=14,
        pad=15
    )

    ax.set_xlabel(
        "Mean Delta Run Expectancy Over Expected",
        fontsize=11
    )

    ax.set_ylabel(
        "Previous Pitch → Current Pitch",
        fontsize=11
    )

    # Add legend and gridlines
    ax.legend(
        title="Handedness Matchup",
        loc="best"
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    # Keep gridlines behind the bars
    ax.set_axisbelow(True)

    # Adjust spacing
    plt.tight_layout()

    # Save each category as a separate image
    output_path = (
        f"results/model_5/analysis/"
        f"model_5_{category.lower()}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    # Close the figure without displaying it
    plt.close()