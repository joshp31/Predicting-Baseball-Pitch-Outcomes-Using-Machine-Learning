import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier


# Set HistGradientBoosting hyperparameters
max_iter = 150
learning_rate = 0.10
max_leaf_nodes = 6
min_samples_leaf = 20
l2_regularization = 1.0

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
        ("categorical", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features),
        ("numerical", "passthrough", numerical_features)
    ]
)

# Build HistGradientBoosting classification pipeline
hist_gradient_boosting = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            early_stopping=False,
            random_state=42
        ))
    ]
)

# Define 5-fold cross-validation grouped by game
cv = GroupKFold(n_splits=5)

# Perform cross-validation on training data
cv_results = cross_validate(
    hist_gradient_boosting,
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

report.append("HISTGRADIENTBOOSTING CLASSIFICATION - 5-FOLD CROSS-VALIDATION")
report.append("=" * 50)
report.append("")
report.append("Model: HistGradientBoosting Classifier")
report.append(f"Maximum iterations: {max_iter}")
report.append(f"Learning rate: {learning_rate}")
report.append(f"Maximum leaf nodes: {max_leaf_nodes}")
report.append(f"Minimum samples per leaf: {min_samples_leaf}")
report.append(f"L2 regularization: {l2_regularization}")
report.append("Early stopping: False")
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
    "results/ml_classification_model/hist_gradient_boosting_results.txt",
    "w"
) as file:
    file.write(report_text)