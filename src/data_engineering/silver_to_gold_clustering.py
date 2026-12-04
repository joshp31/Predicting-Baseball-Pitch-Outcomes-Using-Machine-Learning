import pandas as pd


# Read the silver Statcast data
data = pd.read_csv("data/silver/statcast_data.csv")

# Convert empty or whitespace-only pitch labels to missing values
label_columns = ["pitch_type", "pitch_name"]

for column in label_columns:
    data[column] = data[column].replace(r"^\s*$", pd.NA, regex=True)

# Remove pitches without a known pitch type or pitch name
data = data.dropna(subset=label_columns).copy()

# Remove pitch labels that are not useful for this analysis
excluded_pitch_names = [
    "Other",
    "Unknown",
    "Pitch Out"
]

data = data[
    ~data["pitch_name"].isin(excluded_pitch_names)
].copy()

# Group individual pitch names into broader pitch categories
pitch_categories = {
    "Fastball": [
        "4-Seam Fastball",
        "Sinker",
        "Cutter"
    ],
    "Breaking Ball": [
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

# Create a lookup dictionary for pitch categories
pitch_category_lookup = {
    pitch_name: category
    for category, pitch_names in pitch_categories.items()
    for pitch_name in pitch_names
}

# Add the pitch category column
data["pitch_category"] = data["pitch_name"].map(
    pitch_category_lookup
)

# Remove any pitch labels not included in the category mapping
data = data.dropna(subset=["pitch_category"]).copy()

# Adjust horizontal movement based on pitcher handedness
data["pfx_x_adjusted"] = data["pfx_x"]

# Flip horizontal movement for left-handed pitchers
left_handed = data["p_throws"] == "L"

data.loc[left_handed, "pfx_x_adjusted"] *= -1

# Define the physical pitch features to use for clustering
clustering_features = [
    "release_speed",
    "release_spin_rate",
    "pfx_x_adjusted",
    "pfx_z",
    "spin_axis"
]

# Convert clustering features to numeric values
# Any values that cannot be converted become missing
for column in clustering_features:
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

# Remove rows missing any selected clustering features
data = data.dropna(
    subset=clustering_features
).copy()

# Keep identifiers, labels, and features for later analysis
metadata_columns = [
    "game_pk",
    "game_date",
    "at_bat_number",
    "pitch_number",
    "pitcher",
    "batter",
    "pitch_type",
    "pitch_name",
    "pitch_category"
]

# Build the gold dataset
gold_columns = metadata_columns + clustering_features
gold_data = data[gold_columns].copy()

# Sort pitches into chronological game order
gold_data = gold_data.sort_values(
    ["game_date", "game_pk", "at_bat_number", "pitch_number"]
).reset_index(drop=True)

# Save the gold clustering dataset
gold_data.to_csv(
    "data/gold/clustering_statcast_data.csv",
    index=False
)