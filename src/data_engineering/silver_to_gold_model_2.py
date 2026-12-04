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

required_columns = numeric_columns + [
    "pitch_name",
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

data["handedness_matchup"] = (
    data["p_throws"] == data["stand"]
).map({
    True: "Straight",
    False: "Opposite"
})

data["pitch_name"] = data["pitch_name"].astype(str).str.strip()

# Remove Unknown, Other, and Pitch Out
data = data[
    ~data["pitch_name"].isin(["Unknown", "Other", "Pitch Out"])
].copy()

pitch_category_mapping = {
    # Fastballs
    "4-Seam Fastball": "Fastball",
    "Sinker": "Fastball",
    "Cutter": "Fastball",

    # Offspeed
    "Changeup": "Offspeed",
    "Splitter": "Offspeed",
    "Eephus": "Offspeed",
    "Knuckleball": "Offspeed",

    # Breaking balls
    "Slider": "Breaking",
    "Sweeper": "Breaking",
    "Curveball": "Breaking",
    "Knuckle Curve": "Breaking",
    "Slurve": "Breaking",
    "Screwball": "Breaking"
}

data["pitch_category"] = data["pitch_name"].map(
    pitch_category_mapping
)

# Keep only pitches assigned to one of the three categories
data = data.dropna(subset=["pitch_category"]).copy()

# Used for the overall baseline, without pitch category
situation_columns = [
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b"
]

# Used for the opposite-matchup comparison, including pitch category
category_situation_columns = situation_columns + [
    "pitch_category"
]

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

matchup_group_columns = category_situation_columns + [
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

situation_summary = (
    data.groupby(category_situation_columns)["delta_run_exp"]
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
    on=category_situation_columns,
    how="left"
)

other_matchup_count = (
    data["situation_count"] - data["matchup_count"]
)

other_matchup_sum = (
    data["situation_sum"] - data["matchup_sum"]
)

data["average_delta_run_exp_situation_minus_group"] = (
    other_matchup_sum
    / other_matchup_count.where(other_matchup_count > 0)
)

data["delta_run_exp_above_average_situation_minus_group"] = (
    data["delta_run_exp"]
    - data["average_delta_run_exp_situation_minus_group"]
)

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
    "pitch_category",
    "handedness_matchup",
    "delta_run_exp",
    "average_delta_run_exp_situation",
    "delta_run_exp_over_expected",
    "delta_run_exp_above_average_situation",
    "delta_run_exp_above_average_situation_minus_group"
]

gold_data = data[gold_columns].copy()

gold_data.to_csv(
    "data/gold/model_2_statcast_data.csv",
    index=False
)