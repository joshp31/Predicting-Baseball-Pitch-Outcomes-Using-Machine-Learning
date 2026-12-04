import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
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

# Set optimized classification threshold
threshold = 0.46

# Load classification training and testing datasets
train_data = pd.read_csv(
    "data/gold/ml_classification_train.csv"
)

test_data = pd.read_csv(
    "data/gold/ml_classification_test.csv"
)

# Define target
target = "pitch_outcome"

X_train = train_data.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

y_train = train_data[target]

X_test = test_data.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

y_test = test_data[target]

# Identify numerical and categorical predictors
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

# Preprocess numerical and categorical predictors
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

# Build LightGBM classification pipeline
lightgbm = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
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

# Train final LightGBM model on entire training dataset
lightgbm.fit(X_train, y_train)

# Save final trained model and classification threshold
joblib.dump(
    {
        "model": lightgbm,
        "threshold": threshold
    },
    "results/final_model/lightgbm_final_model.pkl"
)

# Generate predicted probabilities on test dataset
y_probabilities = lightgbm.predict_proba(X_test)[:, 1]

# Apply optimized classification threshold
y_predictions = (
    y_probabilities >= threshold
).astype(int)

# Calculate classification evaluation metrics
accuracy = accuracy_score(y_test, y_predictions)

precision = precision_score(
    y_test,
    y_predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probabilities
)

# Calculate confusion matrix
confusion = confusion_matrix(
    y_test,
    y_predictions
)

# Generate classification report
classification = classification_report(
    y_test,
    y_predictions,
    zero_division=0
)

# Build results report
report = []

report.append("FINAL LIGHTGBM CLASSIFICATION - TEST SET EVALUATION")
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
report.append(f"Classification threshold: {threshold}")
report.append("")

report.append("DATASET INFORMATION")
report.append("-" * 55)
report.append("Training dataset: data/gold/ml_classification_train.csv")
report.append("Testing dataset: data/gold/ml_classification_test.csv")
report.append(f"Training observations: {len(train_data):,}")
report.append(f"Testing observations: {len(test_data):,}")
report.append("")

report.append("TEST SET EVALUATION RESULTS")
report.append("-" * 55)
report.append(f"Accuracy:  {accuracy:.6f}")
report.append(f"Precision: {precision:.6f}")
report.append(f"Recall:    {recall:.6f}")
report.append(f"F1:        {f1:.6f}")
report.append(f"ROC-AUC:   {roc_auc:.6f}")
report.append("")

report.append("CONFUSION MATRIX")
report.append("-" * 55)
report.append("Rows: Actual classes")
report.append("Columns: Predicted classes")
report.append("")
report.append("                 Predicted 0    Predicted 1")
report.append(
    f"Actual 0         {confusion[0, 0]:,}"
    f"            {confusion[0, 1]:,}"
)
report.append(
    f"Actual 1         {confusion[1, 0]:,}"
    f"            {confusion[1, 1]:,}"
)
report.append("")

report.append("CLASSIFICATION REPORT")
report.append("-" * 55)
report.append(classification)

report_text = "\n".join(report)

# Save results report
with open(
    "results/final_model/lightgbm_final_test_results.txt",
    "w"
) as file:
    file.write(report_text)