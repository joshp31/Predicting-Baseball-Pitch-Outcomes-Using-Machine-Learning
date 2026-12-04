import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.base import clone
from lightgbm import LGBMClassifier


# Set LightGBM hyperparameters
n_estimators = 300
learning_rate = 0.10
max_depth = 8
num_leaves = 31
min_child_samples = 50
subsample = 0.10
colsample_bytree = 0.80
reg_lambda = 1.0
class_weight = "balanced"

# Load classification training dataset
data = pd.read_csv("data/gold/ml_classification_train.csv")

# Define target and grouping variable
target = "pitch_outcome"
groups = data["game_pk"]

X = data.drop(columns=[target, "game_pk", "delta_run_exp"])
y = data[target]

# Identify numerical and categorical predictors
numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

# Preprocess numerical and categorical predictors
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

# Set up 5-fold GroupKFold cross-validation
cv = GroupKFold(n_splits=5)

# Generate out-of-fold predicted probabilities
oof_probabilities = np.zeros(len(X))

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    # Build LightGBM classification pipeline
    lightgbm = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                num_leaves=num_leaves,
                min_child_samples=min_child_samples,
                subsample=subsample,
                subsample_freq=1,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                class_weight=class_weight,
                objective="binary",
                random_state=42,
                n_jobs=1,
                verbosity=-1
            ))
        ]
    )

    # Fit model on training folds
    lightgbm.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    # Generate probabilities for validation fold
    oof_probabilities[val_idx] = lightgbm.predict_proba(
        X.iloc[val_idx]
    )[:, 1]

# Define classification thresholds to evaluate
thresholds = np.arange(0.30, 0.71, 0.01)

# Evaluate each threshold
threshold_results = []

for threshold in thresholds:

    # Convert probabilities into class predictions
    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    # Calculate classification metrics
    accuracy = accuracy_score(y, predictions)

    precision = precision_score(
        y,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y,
        predictions,
        zero_division=0
    )

    threshold_results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

# Convert threshold results into a DataFrame
threshold_results = pd.DataFrame(threshold_results)

# Identify threshold with highest F1 score
best_result = threshold_results.loc[
    threshold_results["f1"].idxmax()
]

best_threshold = best_result["threshold"]

# Build results report
report = []

report.append("LIGHTGBM CLASSIFICATION - THRESHOLD OPTIMIZATION")
report.append("=" * 55)
report.append("")
report.append("Model: LightGBM Classifier")
report.append(f"Number of trees: {n_estimators}")
report.append(f"Learning rate: {learning_rate}")
report.append(f"Maximum depth: {max_depth}")
report.append(f"Number of leaves: {num_leaves}")
report.append(f"Minimum child samples: {min_child_samples}")
report.append(f"Subsample: {subsample}")
report.append(f"Column subsample per tree: {colsample_bytree}")
report.append(f"L2 regularization: {reg_lambda}")
report.append(f"Class weight: {class_weight}")
report.append("Cross-validation: GroupKFold (5 folds)")
report.append("Grouping variable: game_pk")
report.append("Training dataset: data/gold/ml_classification_train.csv")
report.append(f"Training observations: {len(data):,}")
report.append(f"Training games: {groups.nunique():,}")
report.append("")

report.append("THRESHOLD SEARCH")
report.append("-" * 55)
report.append("Threshold range: 0.30 to 0.70")
report.append("Threshold increment: 0.01")
report.append("Predictions generated using out-of-fold probabilities")
report.append("")

report.append("THRESHOLD RESULTS")
report.append("-" * 55)
report.append(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
)

for _, result in threshold_results.iterrows():

    report.append(
        f"{result['threshold']:<12.2f}"
        f"{result['accuracy']:<12.6f}"
        f"{result['precision']:<12.6f}"
        f"{result['recall']:<12.6f}"
        f"{result['f1']:<12.6f}"
    )

report.append("")
report.append("BEST THRESHOLD")
report.append("-" * 55)
report.append(f"Optimal Threshold: {best_threshold:.2f}")
report.append(f"Accuracy:          {best_result['accuracy']:.6f}")
report.append(f"Precision:         {best_result['precision']:.6f}")
report.append(f"Recall:            {best_result['recall']:.6f}")
report.append(f"F1:                {best_result['f1']:.6f}")

report.append("")
report.append("NOTE")
report.append("-" * 55)
report.append(
    "The optimal threshold was selected using out-of-fold "
    "predictions from the training dataset."
)
report.append(
    "The separate test dataset was not used during threshold optimization."
)

report_text = "\n".join(report)

# Save results report
with open(
    "results/threshold_tuning/lightgbm_threshold_results.txt",
    "w"
) as file:
    file.write(report_text)