import pandas as pd
import numpy as np


data = pd.read_csv("data/silver/statcast_data.csv")

# Remove whitespace from pitch names
data["pitch_name"] = data["pitch_name"].astype(str).str.strip()

# Sort pitches chronologically within each at-bat
data = data.sort_values(
    ["game_pk", "at_bat_number", "pitch_number"]
).copy()

# Identify the immediately previous pitch in the same at-bat
data["previous_pitch_type"] = (
    data.groupby(
        ["game_pk", "at_bat_number"]
    )["pitch_name"]
    .shift(1)
)

# Identify the previous pitch's velocity
data["previous_release_speed"] = (
    data.groupby(
        ["game_pk", "at_bat_number"]
    )["release_speed"]
    .shift(1)
)

# Calculate total movement for the current pitch
data["total_movement"] = np.sqrt(
    data["pfx_x"] ** 2 + data["pfx_z"] ** 2
)

# Calculate total movement for the previous pitch
data["previous_total_movement"] = (
    data.groupby(
        ["game_pk", "at_bat_number"]
    )["total_movement"]
    .shift(1)
)

# Calculate velocity difference between consecutive pitches
data["velocity_difference"] = (
    data["release_speed"] - data["previous_release_speed"]
)

# Calculate movement difference between consecutive pitches
data["movement_difference"] = (
    data["total_movement"] - data["previous_total_movement"]
)

# Identify whether consecutive pitches have the same pitch type
data["same_pitch_type"] = (
    data["pitch_name"] == data["previous_pitch_type"]
).astype(int)

# Determine whether pitcher and batter have matching handedness
data["handedness_matchup"] = (
    data["p_throws"] == data["stand"]
).map({
    True: "Straight",
    False: "Opposite"
})

# Combine balls and strikes into a count (e.g., 2-1)
data["count"] = (
    data["balls"].astype("Int64").astype("string")
    + "-"
    + data["strikes"].astype("Int64").astype("string")
)

# Count the number of occupied bases
data["runners_on_base"] = (
    data["on_1b"] + data["on_2b"] + data["on_3b"]
)

# Count runners in scoring position (second and third base)
data["runners_in_scoring_position"] = (
    data["on_2b"] + data["on_3b"]
)

# Identify whether all three bases are occupied
data["bases_loaded"] = (
    (data["on_1b"] == 1) &
    (data["on_2b"] == 1) &
    (data["on_3b"] == 1)
).astype(int)

# Identify two-strike situations
data["two_strikes"] = (
    data["strikes"] == 2
).astype(int)

# Identify three-ball situations
data["three_balls"] = (
    data["balls"] == 3
).astype(int)

invalid_pitch_names = ["Unknown", "Other", "Pitch Out"]

# Remove rows where the current or previous pitch is invalid
data = data[
    ~data["pitch_name"].isin(invalid_pitch_names)
    & ~data["previous_pitch_type"].isin(invalid_pitch_names)
].copy()

# Use individual pitch names as pitch types
data["pitch_type"] = data["pitch_name"]

required_columns = [
    "delta_run_exp",
    "pitch_type",
    "previous_pitch_type",
    "handedness_matchup",
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "game_pk"
]

data = data.dropna(
    subset=required_columns
).copy()

# 0 = Zero or negative delta run expectancy (favors pitcher)
# 1 = Positive delta run expectancy (favors batter/offense)
data["pitch_outcome"] = (
    data["delta_run_exp"] > 0
).astype(int)

# Remove columns with substantial missingness and potential leakage
columns_to_drop = [
    "game_date",
    "game_year",
    "game_type",
    "at_bat_number",
    "pitcher",
    "batter",
    "inning_topbot",
    "bat_score",
    "fld_score",
    "pitch_name",
    "estimated_woba_using_speedangle",
    "events",
    "description",
]

data = data.drop(
    columns=columns_to_drop,
    errors="ignore"
)

data = data.dropna().copy()

data.to_csv(
    "data/gold/ml_classification_statcast_data.csv",
    index=False
)