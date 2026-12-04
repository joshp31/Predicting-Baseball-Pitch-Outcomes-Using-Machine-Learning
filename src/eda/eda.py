from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Define input and output paths
INPUT_FILE = Path("data/bronze/statcast_data.csv")
OUTPUT_DIR = Path("results/eda")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


data = pd.read_csv(INPUT_FILE)

total_samples = len(data)
total_columns = len(data.columns)

overview = pd.DataFrame({
    "Metric": [
        "Total samples",
        "Total columns",
        "Unique games",
        "Unique pitchers",
        "Unique batters",
        "Date range start",
        "Date range end",
    ],
    "Value": [
        total_samples,
        total_columns,
        data["game_pk"].nunique(),
        data["pitcher"].nunique(),
        data["batter"].nunique(),
        data["game_date"].min(),
        data["game_date"].max(),
    ],
})

overview.to_csv(
    OUTPUT_DIR / "dataset_overview.csv",
    index=False,
)

missing_values = pd.DataFrame({
    "column": data.columns,
    "missing_count": data.isnull().sum().values,
    "missing_percentage": (
        data.isnull().mean().values * 100
    ),
})

missing_values = missing_values.sort_values(
    "missing_percentage",
    ascending=False,
)

missing_values.to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False,
)

# Check for completely duplicated rows
duplicate_rows = data.duplicated().sum()

# Check for duplicated pitch identifiers
pitch_identifier_columns = [
    "game_pk",
    "at_bat_number",
    "pitch_number",
]

duplicate_pitches = data.duplicated(
    subset=pitch_identifier_columns
).sum()

duplicate_summary = pd.DataFrame({
    "Metric": [
        "Completely duplicated rows",
        "Duplicate pitch identifiers",
    ],
    "Count": [
        duplicate_rows,
        duplicate_pitches,
    ],
})

duplicate_summary.to_csv(
    OUTPUT_DIR / "duplicate_analysis.csv",
    index=False,
)

# Exclude observations with missing target values
target_data = data.dropna(
    subset=["delta_run_exp"]
).copy()

# Apply the project's classification target definition
target_data["pitch_outcome"] = (
    target_data["delta_run_exp"] >= 0
).astype(int)

# Calculate class counts and percentages
target_distribution = (
    target_data["pitch_outcome"]
    .value_counts()
    .sort_index()
    .reindex([0, 1], fill_value=0)
    .rename_axis("pitch_outcome")
    .reset_index(name="sample_count")
)

target_distribution["percentage"] = (
    target_distribution["sample_count"]
    / len(target_data)
    * 100
)

target_distribution["class_description"] = (
    target_distribution["pitch_outcome"]
    .map({
        0: "Negative run expectancy change",
        1: "Nonnegative run expectancy change",
    })
)

target_distribution = target_distribution[
    [
        "pitch_outcome",
        "class_description",
        "sample_count",
        "percentage",
    ]
]

target_distribution.to_csv(
    OUTPUT_DIR / "target_distribution.csv",
    index=False,
)

missing_target = data["delta_run_exp"].isnull().sum()

valid_target = len(target_data)

target_summary = pd.DataFrame({
    "Metric": [
        "Total samples",
        "Samples with valid target",
        "Samples missing target",
        "Percentage missing target",
    ],
    "Value": [
        total_samples,
        valid_target,
        missing_target,
        (missing_target / total_samples * 100)
        if total_samples > 0 else 0,
    ],
})

target_summary.to_csv(
    OUTPUT_DIR / "target_missingness.csv",
    index=False,
)

plt.figure(figsize=(8, 6))

plt.bar(
    ["Class 0: Negative", "Class 1: Nonnegative"],
    target_distribution["sample_count"],
)

plt.title("Classification Target Distribution")
plt.xlabel("Pitch Outcome")
plt.ylabel("Number of Samples")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "target_distribution.png",
    dpi=300,
)

plt.close()

report = []

report.append("STATCAST DATA QUALITY AND TARGET ANALYSIS")
report.append("=" * 60)

report.append("\nSAMPLE COUNT")
report.append("-" * 60)
report.append(f"Total samples: {total_samples:,}")
report.append(f"Total columns: {total_columns:,}")

report.append("\nMISSING VALUES")
report.append("-" * 60)
report.append(
    f"Total missing values: {data.isnull().sum().sum():,}"
)
report.append(
    f"Columns containing missing values: "
    f"{(data.isnull().sum() > 0).sum():,}"
)

report.append("\nDUPLICATE PITCHES")
report.append("-" * 60)
report.append(
    f"Completely duplicated rows: {duplicate_rows:,}"
)
report.append(
    f"Duplicate pitch identifiers: {duplicate_pitches:,}"
)

report.append("\nTARGET DISTRIBUTION")
report.append("-" * 60)
report.append(
    f"Samples with valid target: {valid_target:,}"
)
report.append(
    f"Samples missing target: {missing_target:,}"
)

for _, row in target_distribution.iterrows():
    report.append(
        f"Class {row['pitch_outcome']}: "
        f"{row['sample_count']:,} samples "
        f"({row['percentage']:.2f}%) - "
        f"{row['class_description']}"
    )

with open(
    OUTPUT_DIR / "data_check_report.txt",
    "w",
) as file:
    file.write("\n".join(report))