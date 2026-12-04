import pandas as pd
import numpy as np
import time

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from lightgbm import LGBMClassifier


# Define hyperparameter configurations to test
configurations = [
    # Test number of trees
    {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 300, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 400, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},

    # Test learning rate and number of trees
    {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 8, "num_leaves": 31, "min_child_samples": 20},

    # Test number of leaves
    {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 63, "min_child_samples": 20},
    {"n_estimators": 300, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 63, "min_child_samples": 20},

    # Test maximum depth
    {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 10, "num_leaves": 31, "min_child_samples": 20},
    {"n_estimators": 300, "learning_rate": 0.10, "max_depth": 10, "num_leaves": 31, "min_child_samples": 20},

    # Test minimum child samples
    {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 31, "min_child_samples": 50},
    {"n_estimators": 300, "learning_rate": 0.10, "max_depth": 8, "num_leaves": 31, "min_child_samples": 50}
]

# Set remaining LightGBM parameters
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

# Define classification evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# Store results from every configuration
all_results = []

# Function to save results after each configuration
def save_report():

    report = []

    report.append("LIGHTGBM HYPERPARAMETER TUNING")
    report.append("=" * 60)
    report.append("")
    report.append("Model: LightGBM Classifier")
    report.append("Cross-validation: GroupKFold (5 folds)")
    report.append("Grouping variable: game_pk")
    report.append("Primary evaluation metric: F1")
    report.append("Training dataset: data/gold/ml_classification_train.csv")
    report.append(f"Training observations: {len(data):,}")
    report.append(f"Training games: {groups.nunique():,}")
    report.append(f"Configurations tested: {len(all_results)} / {len(configurations)}")
    report.append("")

    for result in all_results:

        report.append("=" * 60)
        report.append(f"CONFIGURATION {result['configuration']}")
        report.append("=" * 60)

        report.append(f"Number of trees: {result['n_estimators']}")
        report.append(f"Learning rate: {result['learning_rate']}")
        report.append(f"Maximum depth: {result['max_depth']}")
        report.append(f"Number of leaves: {result['num_leaves']}")
        report.append(f"Minimum child samples: {result['min_child_samples']}")
        report.append(f"Subsample: {subsample}")
        report.append(f"Column subsample per tree: {colsample_bytree}")
        report.append(f"L2 regularization: {reg_lambda}")
        report.append(f"Class weight: {class_weight}")
        report.append("")

        report.append("AVERAGE CROSS-VALIDATION RESULTS")
        report.append("-" * 50)
        report.append(f"Mean Accuracy:  {result['accuracy']:.6f}")
        report.append(f"Mean Precision: {result['precision']:.6f}")
        report.append(f"Mean Recall:    {result['recall']:.6f}")
        report.append(f"Mean F1:        {result['f1']:.6f}")
        report.append(f"Mean ROC-AUC:   {result['roc_auc']:.6f}")
        report.append("")

        report.append("STANDARD DEVIATION ACROSS FOLDS")
        report.append("-" * 50)
        report.append(f"Accuracy Std:  {result['accuracy_std']:.6f}")
        report.append(f"Precision Std: {result['precision_std']:.6f}")
        report.append(f"Recall Std:    {result['recall_std']:.6f}")
        report.append(f"F1 Std:        {result['f1_std']:.6f}")
        report.append(f"ROC-AUC Std:   {result['roc_auc_std']:.6f}")
        report.append("")

    # Rank configurations by mean F1
    if all_results:

        ranked_results = sorted(
            all_results,
            key=lambda x: x["f1"],
            reverse=True
        )

        report.append("=" * 60)
        report.append("CONFIGURATION RANKINGS - HIGHEST F1 FIRST")
        report.append("=" * 60)

        for rank, result in enumerate(ranked_results, start=1):

            report.append("")
            report.append(f"Rank {rank}")
            report.append(f"Configuration: {result['configuration']}")
            report.append(f"F1:        {result['f1']:.6f}")
            report.append(f"Accuracy:  {result['accuracy']:.6f}")
            report.append(f"Precision: {result['precision']:.6f}")
            report.append(f"Recall:    {result['recall']:.6f}")
            report.append(f"ROC-AUC:   {result['roc_auc']:.6f}")

        best = ranked_results[0]

        report.append("")
        report.append("=" * 60)
        report.append("BEST CONFIGURATION")
        report.append("=" * 60)
        report.append(f"Configuration: {best['configuration']}")
        report.append(f"Number of trees: {best['n_estimators']}")
        report.append(f"Learning rate: {best['learning_rate']}")
        report.append(f"Maximum depth: {best['max_depth']}")
        report.append(f"Number of leaves: {best['num_leaves']}")
        report.append(f"Minimum child samples: {best['min_child_samples']}")
        report.append(f"Mean F1: {best['f1']:.6f}")

    report_text = "\n".join(report)

    with open("results/hyperparameter_tuning/lightgbm_grid_search_results.txt", "w") as file:
        file.write(report_text)

# Run every hyperparameter configuration
for index, parameters in enumerate(configurations, start=1):

    start_time = time.time()

    print("")
    print("=" * 60)
    print(f"RUNNING CONFIGURATION {index} OF {len(configurations)}")
    print("=" * 60)
    print(parameters)

    # Build LightGBM classification pipeline
    lightgbm = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LGBMClassifier(
                n_estimators=parameters["n_estimators"],
                learning_rate=parameters["learning_rate"],
                max_depth=parameters["max_depth"],
                num_leaves=parameters["num_leaves"],
                min_child_samples=parameters["min_child_samples"],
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

    # Store configuration results
    configuration_result = {
        "configuration": index,
        "n_estimators": parameters["n_estimators"],
        "learning_rate": parameters["learning_rate"],
        "max_depth": parameters["max_depth"],
        "num_leaves": parameters["num_leaves"],
        "min_child_samples": parameters["min_child_samples"],

        "accuracy": np.mean(results["test_accuracy"]),
        "precision": np.mean(results["test_precision"]),
        "recall": np.mean(results["test_recall"]),
        "f1": np.mean(results["test_f1"]),
        "roc_auc": np.mean(results["test_roc_auc"]),

        "accuracy_std": np.std(results["test_accuracy"]),
        "precision_std": np.std(results["test_precision"]),
        "recall_std": np.std(results["test_recall"]),
        "f1_std": np.std(results["test_f1"]),
        "roc_auc_std": np.std(results["test_roc_auc"])
    }

    all_results.append(configuration_result)

    # Save progress after each configuration
    save_report()

# Print final best configuration
best_result = max(all_results, key=lambda x: x["f1"])