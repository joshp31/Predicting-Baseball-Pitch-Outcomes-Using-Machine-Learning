import pandas as pd


# Load the silver dataset
data = pd.read_csv("data/silver/statcast_data.csv")

numeric_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "delta_run_exp"
]

for column in numeric_columns:
    data[column] = pd.to_numeric(data[column], errors="coerce")

# Clean pitch names
data["pitch_name"] = data["pitch_name"].astype(str).str.strip()

# Remove Unknown, Other, and Pitch Out
data = data[
    ~data["pitch_name"].isin(["Unknown", "Other", "Pitch Out"])
].copy()

# Use individual pitch names instead of pitch categories
data["pitch_type"] = data["pitch_name"]

# Sort pitches in chronological order within each at-bat
data = data.sort_values(
    ["game_pk", "at_bat_number", "pitch_number"]
).copy()

# Identify the individual pitch type of the immediately preceding pitch
data["previous_pitch_type"] = (
    data.groupby(["game_pk", "at_bat_number"])["pitch_type"]
    .shift(1)
)

required_columns = numeric_columns + [
    "pitch_type",
    "previous_pitch_type",
    "p_throws",
    "stand"
]

data = data.dropna(subset=required_columns).copy()

# Keep only valid pitcher and batter handedness values
data = data[
    data["p_throws"].isin(["L", "R"])
    & data["stand"].isin(["L", "R"])
].copy()

data = data[
    data["balls"].between(0, 3)
    & data["strikes"].between(0, 2)
    & data["outs_when_up"].between(0, 2)
].copy()

# Keep only valid base occupancy values
data = data[
    data["on_1b"].isin([0, 1])
    & data["on_2b"].isin([0, 1])
    & data["on_3b"].isin([0, 1])
].copy()

# Convert base occupancy to compact integer types
data["on_1b"] = data["on_1b"].astype("int8")
data["on_2b"] = data["on_2b"].astype("int8")
data["on_3b"] = data["on_3b"].astype("int8")

# Create handedness matchup
data["handedness_matchup"] = (
    data["p_throws"] == data["stand"]
).map({
    True: "Straight",
    False: "Opposite"
})

# Used for the overall baseline, without pitch type
situation_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b"
]

# Used for the opposite-matchup comparison, including current and previous pitch types
type_situation_columns = situation_columns + [
    "pitch_type",
    "previous_pitch_type"
]

# Calculate the average outcome for each game situation
data["average_delta_run_exp_situation"] = (
    data.groupby(situation_columns)["delta_run_exp"]
    .transform("mean")
)

# Delta run expectancy above the overall situation average
data["delta_run_exp_above_average_situation"] = (
    data["delta_run_exp"]
    - data["average_delta_run_exp_situation"]
)

data["delta_run_exp_over_expected"] = (
    data["delta_run_exp_above_average_situation"]
)

# Group by game situation, current pitch type, previous pitch type, and handedness matchup
matchup_group_columns = type_situation_columns + [
    "handedness_matchup"
]

matchup_summary = (
    data.groupby(matchup_group_columns)["delta_run_exp"]
    .agg(
        matchup_sum="sum",
        matchup_count="count"
    )
    .reset_index()
)

# Calculate totals across both handedness matchups for each game situation and pitch sequence
situation_summary = (
    data.groupby(type_situation_columns)["delta_run_exp"]
    .agg(
        situation_sum="sum",
        situation_count="count"
    )
    .reset_index()
)

# Merge matchup and situation summaries back into the data
data = data.merge(
    matchup_summary,
    on=matchup_group_columns,
    how="left"
)

data = data.merge(
    situation_summary,
    on=type_situation_columns,
    how="left"
)

# Calculate the opposite matchup's count and sum
other_matchup_count = (
    data["situation_count"] - data["matchup_count"]
)

other_matchup_sum = (
    data["situation_sum"] - data["matchup_sum"]
)

# Calculate the opposite matchup's average outcome for the same game situation and pitch sequence
data["average_delta_run_exp_situation_minus_group"] = (
    other_matchup_sum
    / other_matchup_count.where(other_matchup_count > 0)
)

# Compare each pitch with the opposite matchup's average
data["delta_run_exp_above_average_situation_minus_group"] = (
    data["delta_run_exp"]
    - data["average_delta_run_exp_situation_minus_group"]
)

# Remove intermediate calculation columns
data = data.drop(columns=[
    "situation_sum",
    "situation_count",
    "matchup_sum",
    "matchup_count"
])

gold_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "pitch_type",
    "previous_pitch_type",
    "handedness_matchup",
    "delta_run_exp",
    "average_delta_run_exp_situation",
    "delta_run_exp_over_expected",
    "delta_run_exp_above_average_situation",
    "delta_run_exp_above_average_situation_minus_group"
]

gold_data = data[gold_columns].copy()

# Save the gold dataset
gold_data.to_csv(
    "data/gold/model_5_statcast_data.csv",
    index=False
)