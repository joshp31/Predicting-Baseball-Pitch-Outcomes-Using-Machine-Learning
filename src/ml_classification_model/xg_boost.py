import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


# Set XGBoost hyperparameters
n_estimators = 50
learning_rate = 0.10
max_depth = 4
min_child_weight = 5
subsample = 0.05
colsample_bytree = 0.80
reg_lambda = 1.0
scale_pos_weight = 1.0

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

# Build XGBoost classification pipeline
xgboost = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=1
        ))
    ]
)

# Define 5-fold cross-validation grouped by game
cv = GroupKFold(n_splits=5)

# Perform cross-validation on training data
cv_results = cross_validate(
    xgboost,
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

# Calculate average and standard deviation of metrics
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

means = {
    metric: np.mean(cv_results[f"test_{metric}"])
    for metric in metrics
}

stds = {
    metric: np.std(cv_results[f"test_{metric}"])
    for metric in metrics
}

# Build results report
report = []

report.append("XGBOOST CLASSIFICATION - 5-FOLD CROSS-VALIDATION")
report.append("=" * 50)
report.append("")
report.append("Model: XGBoost Classifier")
report.append(f"Number of trees: {n_estimators}")
report.append(f"Learning rate: {learning_rate}")
report.append(f"Maximum depth: {max_depth}")
report.append(f"Minimum child weight: {min_child_weight}")
report.append(f"Subsample: {subsample}")
report.append(f"Column subsample per tree: {colsample_bytree}")
report.append(f"L2 regularization: {reg_lambda}")
report.append(f"Positive class weight: {scale_pos_weight}")
report.append("Tree method: hist")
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
    report.append(f"Accuracy:  {cv_results['test_accuracy'][i]:.6f}")
    report.append(f"Precision: {cv_results['test_precision'][i]:.6f}")
    report.append(f"Recall:    {cv_results['test_recall'][i]:.6f}")
    report.append(f"F1:        {cv_results['test_f1'][i]:.6f}")
    report.append(f"ROC-AUC:   {cv_results['test_roc_auc'][i]:.6f}")

report.append("")
report.append("AVERAGE CROSS-VALIDATION RESULTS")
report.append("-" * 50)
report.append(f"Mean Accuracy:  {means['accuracy']:.6f}")
report.append(f"Mean Precision: {means['precision']:.6f}")
report.append(f"Mean Recall:    {means['recall']:.6f}")
report.append(f"Mean F1:        {means['f1']:.6f}")
report.append(f"Mean ROC-AUC:   {means['roc_auc']:.6f}")

report.append("")
report.append("STANDARD DEVIATION ACROSS FOLDS")
report.append("-" * 50)
report.append(f"Accuracy Std:  {stds['accuracy']:.6f}")
report.append(f"Precision Std: {stds['precision']:.6f}")
report.append(f"Recall Std:    {stds['recall']:.6f}")
report.append(f"F1 Std:        {stds['f1']:.6f}")
report.append(f"ROC-AUC Std:   {stds['roc_auc']:.6f}")

report_text = "\n".join(report)

# Save results
with open(
    "results/ml_classification_model/xgboost_results.txt",
    "w"
) as file:
    file.write(report_text)