import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# Load classification Gold dataset
data = pd.read_csv("data/gold/ml_classification_statcast_data.csv")

# Define target and grouping variable
target = "pitch_outcome"
groups = data["game_pk"]

# Split data by game (80% training, 20% testing)
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(data, groups=groups)
)

# Create training and testing datasets
train_data = data.iloc[train_indices].copy()
test_data = data.iloc[test_indices].copy()

# Verify that no games appear in both datasets
train_games = set(train_data["game_pk"])
test_games = set(test_data["game_pk"])

assert train_games.isdisjoint(test_games)

# Save datasets
train_data.to_csv(
    "data/gold/ml_classification_train.csv",
    index=False
)

test_data.to_csv(
    "data/gold/ml_classification_test.csv",
    index=False
)