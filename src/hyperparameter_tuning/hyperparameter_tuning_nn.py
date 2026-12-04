import pandas as pd
import numpy as np
import time

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier


# Define Neural Network hyperparameter configurations
configurations = [
    {
        "hidden_layer_sizes": (64,),
        "alpha": 0.0001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (64,),
        "alpha": 0.001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (64,),
        "alpha": 0.0001,
        "learning_rate_init": 0.0005
    },
    {
        "hidden_layer_sizes": (64,),
        "alpha": 0.001,
        "learning_rate_init": 0.0005
    },
    {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.0001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.0001,
        "learning_rate_init": 0.0005
    },
    {
        "hidden_layer_sizes": (128, 64),
        "alpha": 0.001,
        "learning_rate_init": 0.0005
    },
    {
        "hidden_layer_sizes": (128, 64, 32),
        "alpha": 0.0001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (128, 64, 32),
        "alpha": 0.001,
        "learning_rate_init": 0.001
    },
    {
        "hidden_layer_sizes": (128, 64, 32),
        "alpha": 0.0001,
        "learning_rate_init": 0.0005
    },
    {
        "hidden_layer_sizes": (128, 64, 32),
        "alpha": 0.001,
        "learning_rate_init": 0.0005
    }
]

# Set fixed Neural Network hyperparameters
activation = "relu"
solver = "adam"
max_iter = 15
batch_size = 4096
early_stopping = False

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
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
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

# Initialize results storage
all_results = []

# Save updated results report
def save_report():

    report = []

    report.append("NEURAL NETWORK HYPERPARAMETER TUNING")
    report.append("=" * 65)
    report.append("")
    report.append("Model: Multi-Layer Perceptron Classifier")
    report.append(f"Activation function: {activation}")
    report.append(f"Solver: {solver}")
    report.append(f"Maximum iterations: {max_iter}")
    report.append(f"Batch size: {batch_size}")
    report.append(f"Early stopping: {early_stopping}")
    report.append("Cross-validation: GroupKFold (5 folds)")
    report.append("Grouping variable: game_pk")
    report.append("Training dataset: data/gold/ml_classification_train.csv")
    report.append(f"Training observations: {len(data):,}")
    report.append(f"Training games: {groups.nunique():,}")
    report.append(f"Total configurations: {len(configurations)}")
    report.append("")

    report.append("CONFIGURATION RESULTS")
    report.append("-" * 65)

    for result in all_results:

        report.append("")
        report.append(f"Configuration {result['configuration']}")
        report.append(f"Hidden layer sizes: {result['hidden_layer_sizes']}")
        report.append(f"L2 regularization (alpha): {result['alpha']}")
        report.append(
            f"Initial learning rate: {result['learning_rate_init']}"
        )
        report.append(f"Mean Accuracy:  {result['accuracy']:.6f}")
        report.append(f"Mean Precision: {result['precision']:.6f}")
        report.append(f"Mean Recall:    {result['recall']:.6f}")
        report.append(f"Mean F1:        {result['f1']:.6f}")
        report.append(f"Mean ROC-AUC:   {result['roc_auc']:.6f}")
        report.append(f"F1 Std:         {result['f1_std']:.6f}")
        report.append(f"ROC-AUC Std:    {result['roc_auc_std']:.6f}")

    if all_results:

        ranked_results = sorted(
            all_results,
            key=lambda x: x["f1"],
            reverse=True
        )

        report.append("")
        report.append("CONFIGURATION RANKINGS BY F1")
        report.append("-" * 65)

        for rank, result in enumerate(ranked_results, start=1):

            report.append(
                f"{rank}. Configuration {result['configuration']} | "
                f"F1: {result['f1']:.6f} | "
                f"ROC-AUC: {result['roc_auc']:.6f} | "
                f"Accuracy: {result['accuracy']:.6f}"
            )

        best_result = ranked_results[0]

        report.append("")
        report.append("BEST CONFIGURATION")
        report.append("-" * 65)
        report.append(
            f"Configuration: {best_result['configuration']}"
        )
        report.append(
            f"Hidden layer sizes: {best_result['hidden_layer_sizes']}"
        )
        report.append(f"Alpha: {best_result['alpha']}")
        report.append(
            f"Learning rate: {best_result['learning_rate_init']}"
        )
        report.append(f"Mean Accuracy:  {best_result['accuracy']:.6f}")
        report.append(f"Mean Precision: {best_result['precision']:.6f}")
        report.append(f"Mean Recall:    {best_result['recall']:.6f}")
        report.append(f"Mean F1:        {best_result['f1']:.6f}")
        report.append(f"Mean ROC-AUC:   {best_result['roc_auc']:.6f}")

    report_text = "\n".join(report)

    with open(
        "results/hyperparameter_tuning/neural_network_grid_search_results.txt",
        "w"
    ) as file:
        file.write(report_text)


# Run hyperparameter configurations
for i, config in enumerate(configurations, start=1):

    print("")
    print("=" * 65)
    print(f"Running Configuration {i}/{len(configurations)}")
    print("=" * 65)

    print(f"Hidden layer sizes: {config['hidden_layer_sizes']}")
    print(f"Alpha: {config['alpha']}")
    print(f"Learning rate: {config['learning_rate_init']}")

    start_time = time.time()

    # Build Neural Network classification pipeline
    neural_network = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=config["hidden_layer_sizes"],
                activation=activation,
                solver=solver,
                alpha=config["alpha"],
                learning_rate_init=config["learning_rate_init"],
                max_iter=max_iter,
                batch_size=batch_size,
                early_stopping=early_stopping,
                random_state=42,
                verbose=False
            ))
        ]
    )

    # Perform cross-validation
    results = cross_validate(
        neural_network,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    elapsed_time = time.time() - start_time

    # Store configuration results
    result = {
        "configuration": i,
        "hidden_layer_sizes": config["hidden_layer_sizes"],
        "alpha": config["alpha"],
        "learning_rate_init": config["learning_rate_init"],
        "accuracy": np.mean(results["test_accuracy"]),
        "precision": np.mean(results["test_precision"]),
        "recall": np.mean(results["test_recall"]),
        "f1": np.mean(results["test_f1"]),
        "roc_auc": np.mean(results["test_roc_auc"]),
        "f1_std": np.std(results["test_f1"]),
        "roc_auc_std": np.std(results["test_roc_auc"])
    }

    all_results.append(result)

    # Save updated report after each configuration
    save_report()

# Display best configuration
best_result = max(all_results, key=lambda x: x["f1"])