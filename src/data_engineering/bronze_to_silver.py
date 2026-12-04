import pandas as pd


# Read the bronze Statcast data
data = pd.read_csv("data/bronze/statcast_data.csv")

# Remove rows that are identical across all original columns
data = data.drop_duplicates()

# Standardize pitch names
pitch_name_mapping = {
    "Split-Finger": "Splitter",
    "Forkball": "Splitter",
    "Slow Curve": "Curveball"
}

data["pitch_name"] = data["pitch_name"].replace(pitch_name_mapping)

# Standardize pitch types using Statcast pitch codes
pitch_type_mapping = {
    "FS": "ST",  # Split-Finger to Splitter
    "FO": "ST",  # Forkball to Splitter
    "SC": "CU"   # Slow Curve to Curveball
}

data["pitch_type"] = data["pitch_type"].replace(pitch_type_mapping)

# Convert game_date to a proper datetime type
data["game_date"] = pd.to_datetime(data["game_date"], errors="coerce")

# Convert base-runner IDs into binary occupancy indicators
# 0 = base is empty; 1 = base is occupied
runner_columns = ["on_1b", "on_2b", "on_3b"]

for column in runner_columns:
    data[column] = data[column].notna().astype("int8")

# Sort pitches into chronological game order
data = data.sort_values(
    ["game_date", "game_pk", "at_bat_number", "pitch_number"]
).reset_index(drop=True)

# Save the silver dataset
data.to_csv("data/silver/statcast_data.csv", index=False)