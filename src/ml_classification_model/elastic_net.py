import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Set Elastic Net hyperparameters
C = 0.01
l1_ratio = 0.25
max_iter = 1000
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
        ("numerical", StandardScaler(), numerical_features)
    ]
)

# Build Elastic Net Logistic Regression pipeline
elastic_net = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=C,
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=42
        ))
    ]
)

# Define 5-fold cross-validation grouped by game
cv = GroupKFold(n_splits=5)

# Perform cross-validation on training data
cv_results = cross_validate(
    elastic_net,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    },
    n_jobs=1,
    return_train_score=False
)

# Calculate metrics for each fold
accuracy_scores = cv_results["test_accuracy"]
precision_scores = cv_results["test_precision"]
recall_scores = cv_results["test_recall"]
f1_scores = cv_results["test_f1"]
roc_auc_scores = cv_results["test_roc_auc"]

# Calculate average metrics
mean_accuracy = accuracy_scores.mean()
mean_precision = precision_scores.mean()
mean_recall = recall_scores.mean()
mean_f1 = f1_scores.mean()
mean_roc_auc = roc_auc_scores.mean()

# Build results report
results = []

results.append("ELASTIC NET LOGISTIC REGRESSION - 5-FOLD CROSS-VALIDATION")
results.append("=" * 50)
results.append("")
results.append("Model: Elastic Net Logistic Regression")
results.append(f"C: {C}")
results.append(f"L1 ratio: {l1_ratio}")
results.append(f"Maximum iterations: {max_iter}")
results.append(f"Class weight: {class_weight}")
results.append("Cross-validation: GroupKFold (5 folds)")
results.append("Grouping variable: game_pk")
results.append("Training dataset: data/gold/ml_classification_train.csv")
results.append(f"Training observations: {len(X):,}")
results.append(f"Training games: {groups.nunique():,}")
results.append("")

results.append("FOLD RESULTS")
results.append("-" * 50)

for i in range(5):
    results.append(f"\nFold {i + 1}")
    results.append(f"Accuracy:  {accuracy_scores[i]:.6f}")
    results.append(f"Precision: {precision_scores[i]:.6f}")
    results.append(f"Recall:    {recall_scores[i]:.6f}")
    results.append(f"F1:        {f1_scores[i]:.6f}")
    results.append(f"ROC-AUC:   {roc_auc_scores[i]:.6f}")

results.append("")
results.append("AVERAGE CROSS-VALIDATION RESULTS")
results.append("-" * 50)
results.append(f"Mean Accuracy:  {mean_accuracy:.6f}")
results.append(f"Mean Precision: {mean_precision:.6f}")
results.append(f"Mean Recall:    {mean_recall:.6f}")
results.append(f"Mean F1:        {mean_f1:.6f}")
results.append(f"Mean ROC-AUC:   {mean_roc_auc:.6f}")

results.append("")
results.append("STANDARD DEVIATION ACROSS FOLDS")
results.append("-" * 50)
results.append(f"Accuracy Std:  {accuracy_scores.std():.6f}")
results.append(f"Precision Std: {precision_scores.std():.6f}")
results.append(f"Recall Std:    {recall_scores.std():.6f}")
results.append(f"F1 Std:        {f1_scores.std():.6f}")
results.append(f"ROC-AUC Std:   {roc_auc_scores.std():.6f}")

# Write results to text file
with open("results/ml_classification_model/elastic_net_results.txt", "w") as file:
    file.write("\n".join(results))