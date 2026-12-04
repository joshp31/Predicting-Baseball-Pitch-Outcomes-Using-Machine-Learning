import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# Set Random Forest hyperparameters
n_estimators = 100
max_depth = 20
min_samples_split = 5
min_samples_leaf = 2
max_features = "sqrt"
max_samples = 0.10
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

# Build Random Forest classification pipeline
random_forest = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_samples=max_samples,
            class_weight=class_weight,
            bootstrap=True,
            random_state=42,
            n_jobs=1
        ))
    ]
)

# Define 5-fold cross-validation grouped by game
cv = GroupKFold(n_splits=5)

# Perform cross-validation on training data
cv_results = cross_validate(
    random_forest,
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

report.append("RANDOM FOREST CLASSIFICATION - 5-FOLD CROSS-VALIDATION")
report.append("=" * 50)
report.append("")
report.append("Model: Random Forest Classifier")
report.append(f"Number of trees: {n_estimators}")
report.append(f"Maximum depth: {max_depth}")
report.append(f"Minimum samples per split: {min_samples_split}")
report.append(f"Minimum samples per leaf: {min_samples_leaf}")
report.append(f"Maximum features: {max_features}")
report.append(f"Maximum samples per tree: {max_samples}")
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
    "results/ml_classification_model/random_forest_results.txt",
    "w"
) as file:
    file.write(report_text)