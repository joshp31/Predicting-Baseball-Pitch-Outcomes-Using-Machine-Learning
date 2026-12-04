import pandas as pd


data = pd.read_csv("data/silver/statcast_data.csv")

# These columns describe the game situation and handedness matchup
feature_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "p_throws",
    "stand"
]

target_column = "delta_run_exp"

# Convert the selected columns to numeric values
# Invalid values become NaN so they can be removed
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
    data[column] = pd.to_numeric(
        data[column],
        errors="coerce"
    )

# Remove rows missing required predictors or the target
required_columns = feature_columns + [target_column]

data = data.dropna(
    subset=required_columns
).copy()

# Keep only valid pitcher and batter handedness labels
data = data[
    data["p_throws"].isin(["R", "L"])
    & data["stand"].isin(["R", "L"])
].copy()

# Keep valid ball counts, strike counts, and outs
data = data[
    data["balls"].isin([0, 1, 2, 3])
    & data["strikes"].isin([0, 1, 2])
    & data["outs_when_up"].isin([0, 1, 2])
].copy()

# Base occupancy:
# 0 = unoccupied
# 1 = occupied
base_columns = ["on_1b", "on_2b", "on_3b"]

for column in base_columns:
    data = data[
        data[column].isin([0, 1])
    ].copy()

    data[column] = data[column].astype("int8")

# Straight: pitcher and batter have the same handedness
# Opposite: pitcher and batter have different handedness
data["handedness_matchup"] = (
    data["p_throws"] == data["stand"]
).map({
    True: "Straight",
    False: "Opposite"
})

# Define the exact game situation using:
# - Ball count
# - Strike count
# - Number of outs
# - Occupancy of first, second, and third base
# Handedness is excluded so the two matchup groups can be compared
situation_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b"
]

# Average delta run expectancy for all pitches in the same situation
data["average_delta_run_exp_situation"] = (
    data.groupby(situation_columns)["delta_run_exp"]
    .transform("mean")
)

# Difference between an individual pitch and the average
# for pitches thrown in the same game situation
data["delta_run_exp_above_average_situation"] = (
    data["delta_run_exp"]
    - data["average_delta_run_exp_situation"]
)

data["delta_run_exp_over_expected"] = (
    data["delta_run_exp_above_average_situation"]
)

# Calculate the sum and count for each game situation
situation_stats = (
    data.groupby(situation_columns)["delta_run_exp"]
    .agg(["sum", "count"])
    .reset_index()
    .rename(columns={
        "sum": "situation_sum",
        "count": "situation_count"
    })
)

# Calculate the sum and count for each situation and matchup
situation_matchup_columns = (
    situation_columns + ["handedness_matchup"]
)

matchup_stats = (
    data.groupby(situation_matchup_columns)["delta_run_exp"]
    .agg(["sum", "count"])
    .reset_index()
    .rename(columns={
        "sum": "matchup_sum",
        "count": "matchup_count"
    })
)

# Join the situation statistics onto every pitch
data = data.merge(
    situation_stats,
    on=situation_columns,
    how="left"
)

# Join the situation-and-matchup statistics onto every pitch
data = data.merge(
    matchup_stats,
    on=situation_matchup_columns,
    how="left"
)

# Remove the current matchup's sum and count from the situation totals.
# This leaves only pitches from the opposite matchup in the same situation.
other_matchup_count = (
    data["situation_count"] - data["matchup_count"]
)

other_matchup_sum = (
    data["situation_sum"] - data["matchup_sum"]
)

# Calculate the average delta run expectancy for the other matchup
# in the exact same game situation
data["average_delta_run_exp_situation_minus_group"] = (
    other_matchup_sum
    / other_matchup_count.where(other_matchup_count > 0)
)

# Compare the actual pitch against the other matchup's situation average
# For Straight pitches, this compares against Opposite pitches
# For Opposite pitches, this compares against Straight pitches
data["delta_run_exp_above_average_situation_minus_group"] = (
    data["delta_run_exp"]
    - data["average_delta_run_exp_situation_minus_group"]
)

# Remove temporary calculation columns
data = data.drop(columns=[
    "situation_sum",
    "situation_count",
    "matchup_sum",
    "matchup_count"
])

# Select only the columns needed for Model 1 and analysis
# Variable names standardized to match Models 2-5
gold_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "handedness_matchup",
    "delta_run_exp",
    "average_delta_run_exp_situation",
    "delta_run_exp_over_expected",
    "delta_run_exp_above_average_situation",
    "average_delta_run_exp_situation_minus_group",
    "delta_run_exp_above_average_situation_minus_group"
]

# Keep only the selected columns
gold_data = data[gold_columns].copy()

# Save the gold dataset
gold_data.to_csv(
    "data/gold/model_1_statcast_data.csv",
    index=False
)