import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier


# Set Neural Network hyperparameters
hidden_layer_sizes = (128, 64)
activation = "relu"
solver = "adam"
alpha = 0.0001
learning_rate_init = 0.001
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

# Build Neural Network classification pipeline
neural_network = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            batch_size=batch_size,
            early_stopping=early_stopping,
            random_state=42,
            verbose=False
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
    neural_network,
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

report.append("NEURAL NETWORK CLASSIFICATION - 5-FOLD CROSS-VALIDATION")
report.append("=" * 55)
report.append("")
report.append("Model: Multi-Layer Perceptron Classifier")
report.append(f"Hidden layer sizes: {hidden_layer_sizes}")
report.append(f"Activation function: {activation}")
report.append(f"Solver: {solver}")
report.append(f"L2 regularization (alpha): {alpha}")
report.append(f"Initial learning rate: {learning_rate_init}")
report.append(f"Maximum iterations: {max_iter}")
report.append(f"Batch size: {batch_size}")
report.append(f"Early stopping: {early_stopping}")
report.append("Cross-validation: GroupKFold (5 folds)")
report.append("Grouping variable: game_pk")
report.append("Training dataset: data/gold/ml_classification_train.csv")
report.append(f"Training observations: {len(data):,}")
report.append(f"Training games: {groups.nunique():,}")
report.append("")

report.append("FOLD RESULTS")
report.append("-" * 55)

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
report.append("-" * 55)
report.append(f"Mean Accuracy:  {np.mean(results['test_accuracy']):.6f}")
report.append(f"Mean Precision: {np.mean(results['test_precision']):.6f}")
report.append(f"Mean Recall:    {np.mean(results['test_recall']):.6f}")
report.append(f"Mean F1:        {np.mean(results['test_f1']):.6f}")
report.append(f"Mean ROC-AUC:   {np.mean(results['test_roc_auc']):.6f}")

report.append("")
report.append("STANDARD DEVIATION ACROSS FOLDS")
report.append("-" * 55)
report.append(f"Accuracy Std:  {np.std(results['test_accuracy']):.6f}")
report.append(f"Precision Std: {np.std(results['test_precision']):.6f}")
report.append(f"Recall Std:    {np.std(results['test_recall']):.6f}")
report.append(f"F1 Std:        {np.std(results['test_f1']):.6f}")
report.append(f"ROC-AUC Std:   {np.std(results['test_roc_auc']):.6f}")

report_text = "\n".join(report)

# Save results report
with open("results/ml_classification_model/neural_network_results.txt", "w") as file:
    file.write(report_text)