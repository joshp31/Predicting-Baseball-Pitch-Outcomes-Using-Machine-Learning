import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from scipy import sparse


# Set SHAP analysis parameters
sample_size = 5000
random_state = 42

# Load saved final LightGBM model
saved_model = joblib.load(
    "results/final_model/lightgbm_final_model.pkl"
)

saved_pipeline = saved_model["model"]
threshold = saved_model["threshold"]

# Load classification testing dataset
test_data = pd.read_csv(
    "data/gold/ml_classification_test.csv"
)

# Define target
target = "pitch_outcome"

X_test = test_data.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

y_test = test_data[target]

# Sample testing observations
test_sample = test_data.sample(
    n=min(sample_size, len(test_data)),
    random_state=random_state
)

X_sample = test_sample.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

y_sample = test_sample[target]

# Separate preprocessing pipeline from LightGBM estimator
if hasattr(saved_pipeline, "steps"):

    preprocessing = saved_pipeline[:-1]
    lightgbm = saved_pipeline.steps[-1][1]

    X_transformed = preprocessing.transform(X_sample)

    feature_names = preprocessing.get_feature_names_out()

else:

    lightgbm = saved_pipeline
    X_transformed = X_sample
    feature_names = X_sample.columns.to_numpy()

# Convert sparse matrix to dense array if necessary
if sparse.issparse(X_transformed):

    X_transformed = X_transformed.toarray()

else:

    X_transformed = np.asarray(X_transformed)

feature_names = np.asarray(feature_names)

# Verify feature dimensions
if X_transformed.shape[1] != len(feature_names):

    raise ValueError(
        "Transformed feature names do not match the "
        "number of model input features."
    )

# Calculate SHAP values
explainer = shap.TreeExplainer(lightgbm)

shap_explanation = explainer(X_transformed)

shap_values = shap_explanation.values

# Handle different SHAP output formats
if isinstance(shap_values, list):

    shap_values = shap_values[1]

elif shap_values.ndim == 3:

    if shap_values.shape[2] == 2:

        shap_values = shap_values[:, :, 1]

    elif shap_values.shape[0] == 2:

        shap_values = shap_values[1]

# Identify original feature associated with each encoded feature
original_features = X_sample.columns.tolist()

encoded_feature_mapping = []

for encoded_feature in feature_names:

    clean_name = encoded_feature.split("__", 1)[-1]

    matching_features = [
        feature
        for feature in original_features
        if (
            clean_name == feature
            or clean_name.startswith(feature + "_")
        )
    ]

    if matching_features:

        original_feature = max(
            matching_features,
            key=len
        )

    else:

        original_feature = clean_name

    encoded_feature_mapping.append(original_feature)

# Verify SHAP dimensions
if shap_values.shape[1] != len(encoded_feature_mapping):

    raise ValueError(
        "SHAP values do not match the encoded feature mapping."
    )

# Calculate mean absolute SHAP importance for encoded features
encoded_importance = pd.DataFrame({
    "encoded_feature": feature_names,
    "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
    "original_feature": encoded_feature_mapping
})

encoded_importance = encoded_importance.sort_values(
    by="mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

# Aggregate SHAP contributions by original feature
# Sum encoded SHAP values before calculating absolute importance
aggregated_shap_values = np.zeros(
    (len(X_sample), len(original_features))
)

for encoded_index, original_feature in enumerate(
    encoded_feature_mapping
):

    original_index = original_features.index(
        original_feature
    )

    aggregated_shap_values[:, original_index] += (
        shap_values[:, encoded_index]
    )

# Calculate mean absolute SHAP importance by original feature
importance_df = pd.DataFrame({
    "feature": original_features,
    "mean_absolute_shap": np.abs(
        aggregated_shap_values
    ).mean(axis=0)
})

importance_df = importance_df.sort_values(
    by="mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

importance_df.insert(
    0,
    "rank",
    range(1, len(importance_df) + 1)
)

# Build results report
report = []

report.append("LIGHTGBM SHAP FEATURE IMPORTANCE")
report.append("=" * 55)
report.append("")
report.append("Model: Final LightGBM Classifier")
report.append("Importance method: SHAP (TreeExplainer)")
report.append("SHAP output: Class 1")
report.append(f"Classification threshold: {threshold}")
report.append(f"Testing observations sampled: {len(X_sample):,}")
report.append(f"Random state: {random_state}")
report.append("")

report.append("FEATURE IMPORTANCE DEFINITIONS")
report.append("-" * 55)
report.append(
    "Mean absolute SHAP: Average absolute contribution "
    "of a feature to the model output."
)
report.append(
    "Larger values indicate greater influence on model predictions."
)
report.append(
    "Positive SHAP values push predictions toward class 1."
)
report.append(
    "Negative SHAP values push predictions toward class 0."
)
report.append(
    "Categorical feature contributions are aggregated "
    "across their one-hot encoded columns."
)
report.append("")

report.append("SHAP FEATURE IMPORTANCE RANKINGS")
report.append("-" * 55)

for _, row in importance_df.iterrows():

    report.append(
        f"{int(row['rank']):>3}. {row['feature']}"
    )

    report.append(
        f"     Mean absolute SHAP: "
        f"{row['mean_absolute_shap']:.6f}"
    )

    report.append("")

report_text = "\n".join(report)

# Save results report
with open(
    "results/feature_importance_final_model/lightgbm_shap_importance.txt",
    "w"
) as file:

    file.write(report_text)

# Create SHAP summary beeswarm plot
# Displays the top 20 encoded features
shap_plot = shap.Explanation(
    values=shap_values,
    base_values=shap_explanation.base_values,
    data=X_transformed,
    feature_names=feature_names
)

plt.figure(figsize=(12, 9))

shap.plots.beeswarm(
    shap_plot,
    max_display=20,
    show=False
)

plt.title("LightGBM SHAP Summary Plot")

plt.tight_layout()

plt.savefig(
    "results/feature_importance_final_model/lightgbm_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Create aggregated SHAP feature importance chart
top_features = importance_df.head(20).copy()

plt.figure(figsize=(12, 8))

plt.barh(
    top_features["feature"],
    top_features["mean_absolute_shap"]
)

plt.gca().invert_yaxis()

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.title("LightGBM SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    "results/feature_importance_final_model/lightgbm_shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()