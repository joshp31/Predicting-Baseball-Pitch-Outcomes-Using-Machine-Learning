from datetime import date, timedelta
from calendar import monthrange
import pandas as pd
from pybaseball import statcast


# Define the date range
START_DATE = date(2021, 3, 1)
END_DATE = date(2026, 12, 4)

# Select columns relevant to pitch prediction and sequence analysis
columns_to_keep = [
    "game_pk",
    "game_date",
    "game_year",
    "game_type",
    "at_bat_number",
    "pitch_number",
    "pitcher",
    "batter",
    "pitch_type",
    "pitch_name",
    "release_speed",
    "effective_speed",
    "release_spin_rate",
    "spin_axis",
    "pfx_x",
    "pfx_z",
    "plate_x",
    "plate_z",
    "release_extension",
    "stand",
    "p_throws",
    "balls",
    "strikes",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    "inning",
    "inning_topbot",
    "bat_score",
    "fld_score",
    "delta_run_exp",
    "events",
    "description",
    "estimated_woba_using_speedangle",
]

# Store the monthly data in memory
monthly_dataframes = []

current_year = START_DATE.year
current_month = START_DATE.month

while date(current_year, current_month, 1) <= END_DATE:

    # Pull data during the regular baseball season
    if 3 <= current_month <= 10:

        month_start = date(current_year, current_month, 1)
        last_day = monthrange(current_year, current_month)[1]
        month_end = date(current_year, current_month, last_day)

        # Respect the overall date range
        month_start = max(month_start, START_DATE)
        month_end = min(month_end, END_DATE)

        # Retrieve Statcast pitch-level data
        monthly_data = statcast(
            start_dt=month_start.isoformat(),
            end_dt=month_end.isoformat(),
            verbose=False,
        )

        if not monthly_data.empty:

            # Keep regular-season games only
            if "game_type" in monthly_data.columns:
                monthly_data = monthly_data.loc[
                    monthly_data["game_type"] == "R"
                ].copy()

            # Retain the selected columns
            monthly_data = monthly_data.reindex(
                columns=columns_to_keep
            )

            if not monthly_data.empty:
                monthly_dataframes.append(monthly_data)

    # Advance to the next month
    if current_month == 12:
        current_year += 1
        current_month = 1
    else:
        current_month += 1


# Combine all retrieved data into one DataFrame
if monthly_dataframes:

    statcast_data = pd.concat(
        monthly_dataframes,
        ignore_index=True,
    )

    # Remove duplicate pitches
    statcast_data = statcast_data.drop_duplicates(
        subset=["game_pk", "at_bat_number", "pitch_number"]
    )

    # Convert dates and sort pitches chronologically
    statcast_data["game_date"] = pd.to_datetime(
        statcast_data["game_date"],
        errors="coerce",
    )

    statcast_data = statcast_data.sort_values(
        ["game_date", "game_pk", "at_bat_number", "pitch_number"]
    )

    # Save the complete dataset as one CSV
    statcast_data.to_csv("data/bronze/statcast_data.csv", index=False)