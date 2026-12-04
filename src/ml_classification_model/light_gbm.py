import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier


# Set LightGBM hyperparameters
n_estimators = 200
learning_rate = 0.10
max_depth = 8
num_leaves = 31
min_child_samples = 20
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

# Set up 5-fold GroupKFold cross-validation
cv = GroupKFold(n_splits=5)

# Define classification evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# Perform cross-validation
results = cross_validate(
    lightgbm,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)

# Build results report
report = []

report.append("LIGHTGBM CLASSIFICATION - 5-FOLD CROSS-VALIDATION")
report.append("=" * 50)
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

report.append("FOLD RESULTS")
report.append("-" * 50)

for i in range(5):
    report.append("")
    report.append(f"Fold {i + 1}")
    report.append(f"Accuracy:  {results['test_accuracy'][i]:.6f}")
    report.append(f"Precision: {results['test_precision'][i]:.6f}")
    report.append(f"Recall:    {results['test_recall'][i]:.6f}")
    report.append(f"F1:        {results['test_f1'][i]:.6f}")
    report.append(f"ROC-AUC:   {results['test_roc_auc'][i]:.6f}")

report.append("")
report.append("AVERAGE CROSS-VALIDATION RESULTS")
report.append("-" * 50)
report.append(f"Mean Accuracy:  {np.mean(results['test_accuracy']):.6f}")
report.append(f"Mean Precision: {np.mean(results['test_precision']):.6f}")
report.append(f"Mean Recall:    {np.mean(results['test_recall']):.6f}")
report.append(f"Mean F1:        {np.mean(results['test_f1']):.6f}")
report.append(f"Mean ROC-AUC:   {np.mean(results['test_roc_auc']):.6f}")

report.append("")
report.append("STANDARD DEVIATION ACROSS FOLDS")
report.append("-" * 50)
report.append(f"Accuracy Std:  {np.std(results['test_accuracy']):.6f}")
report.append(f"Precision Std: {np.std(results['test_precision']):.6f}")
report.append(f"Recall Std:    {np.std(results['test_recall']):.6f}")
report.append(f"F1 Std:        {np.std(results['test_f1']):.6f}")
report.append(f"ROC-AUC Std:   {np.std(results['test_roc_auc']):.6f}")

report_text = "\n".join(report)

# Save results report
with open("results/ml_classification_model/lightgbm_results.txt", "w") as file:
    file.write(report_text)