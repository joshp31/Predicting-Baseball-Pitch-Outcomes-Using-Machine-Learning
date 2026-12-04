import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score


# Set permutation importance parameters
sample_size = 50000
n_repeats = 5
random_state = 42

# Load saved final LightGBM model and threshold
saved_model = joblib.load(
    "results/final_model/lightgbm_final_model.pkl"
)

lightgbm = saved_model["model"]
threshold = saved_model["threshold"]

# Load classification testing dataset
test_data = pd.read_csv(
    "data/gold/ml_classification_test.csv"
)

# Define target
target = "pitch_outcome"

# Sample testing observations for computational efficiency
test_sample = test_data.sample(
    n=min(sample_size, len(test_data)),
    random_state=random_state
)

X_test_sample = test_sample.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

y_test_sample = test_sample[target]

# Define F1 scoring function using optimized threshold
def threshold_f1_scorer(estimator, X, y):

    probabilities = estimator.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return f1_score(
        y,
        predictions,
        zero_division=0
    )


# Calculate baseline F1 score
baseline_f1 = threshold_f1_scorer(
    lightgbm,
    X_test_sample,
    y_test_sample
)

# Calculate permutation importance
permutation_results = permutation_importance(
    estimator=lightgbm,
    X=X_test_sample,
    y=y_test_sample,
    scoring=threshold_f1_scorer,
    n_repeats=n_repeats,
    random_state=random_state,
    n_jobs=1
)

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "feature": X_test_sample.columns,
    "mean_f1_decrease": permutation_results.importances_mean,
    "std_f1_decrease": permutation_results.importances_std
})

# Sort features by mean F1 decrease
importance_df = importance_df.sort_values(
    by="mean_f1_decrease",
    ascending=False
).reset_index(drop=True)

# Add ranking
importance_df.insert(
    0,
    "rank",
    range(1, len(importance_df) + 1)
)

# Build results report
report = []

report.append("LIGHTGBM PERMUTATION FEATURE IMPORTANCE")
report.append("=" * 55)
report.append("")
report.append("Model: Final LightGBM Classifier")
report.append("Importance method: Permutation Importance")
report.append("Scoring metric: F1")
report.append(f"Classification threshold: {threshold}")
report.append(f"Baseline F1: {baseline_f1:.6f}")
report.append(f"Testing observations sampled: {len(test_sample):,}")
report.append(f"Permutation repetitions: {n_repeats}")
report.append(f"Random state: {random_state}")
report.append("")

report.append("FEATURE IMPORTANCE DEFINITIONS")
report.append("-" * 55)
report.append(
    "Mean F1 decrease: Average reduction in F1 after randomly "
    "shuffling a feature."
)
report.append(
    "Standard deviation: Variation in F1 decrease across "
    "permutation repetitions."
)
report.append(
    "Larger positive values indicate greater predictive importance."
)
report.append(
    "Negative values indicate that shuffling the feature improved "
    "F1 on average."
)
report.append("")

report.append("PERMUTATION IMPORTANCE RANKINGS")
report.append("-" * 55)

for _, row in importance_df.iterrows():

    report.append(
        f"{int(row['rank']):>3}. {row['feature']}"
    )

    report.append(
        f"     Mean F1 decrease: {row['mean_f1_decrease']:.6f}"
    )

    report.append(
        f"     Standard deviation: {row['std_f1_decrease']:.6f}"
    )

    report.append("")

report_text = "\n".join(report)

# Save results report
with open(
    "results/feature_importance_final_model/lightgbm_permutation_importance.txt",
    "w"
) as file:
    file.write(report_text)

# Display top 20 features
top_features = importance_df.head(20).copy()

# Create permutation importance chart
plt.figure(figsize=(12, 8))

plt.barh(
    top_features["feature"],
    top_features["mean_f1_decrease"],
    xerr=top_features["std_f1_decrease"]
)

plt.gca().invert_yaxis()

plt.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

plt.xlabel("Mean Decrease in F1")
plt.ylabel("Feature")
plt.title("LightGBM Permutation Feature Importance")

plt.tight_layout()

plt.savefig(
    "results/feature_importance_final_model/lightgbm_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()