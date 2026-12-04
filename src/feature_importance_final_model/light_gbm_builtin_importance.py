import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt


# Load saved final LightGBM model
saved_model = joblib.load(
    "results/final_model/lightgbm_final_model.pkl"
)
    
lightgbm = saved_model["model"]

# Access fitted preprocessing and LightGBM classifier
preprocessor = lightgbm.named_steps["preprocessor"]
classifier = lightgbm.named_steps["classifier"]

# Load training dataset to identify original predictor names
train_data = pd.read_csv(
    "data/gold/ml_classification_train.csv"
)

target = "pitch_outcome"

X_train = train_data.drop(
    columns=[target, "game_pk", "delta_run_exp"]
)

# Identify numerical and categorical predictors
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "string", "bool"]
).columns.tolist()

# Get fitted OneHotEncoder
encoder = preprocessor.named_transformers_["categorical"]

# Identify original feature corresponding to each encoded category
encoded_feature_mapping = []

for feature, categories in zip(
    categorical_features,
    encoder.categories_
):
    encoded_feature_mapping.extend(
        [feature] * len(categories)
    )

# Add numerical feature names
encoded_feature_mapping.extend(numerical_features)

# Get built-in LightGBM importance values
gain_importances = classifier.booster_.feature_importance(
    importance_type="gain"
)

split_importances = classifier.booster_.feature_importance(
    importance_type="split"
)

# Verify feature mapping matches model feature count
if len(encoded_feature_mapping) != len(gain_importances):
    raise ValueError(
        "Feature mapping does not match the number of LightGBM features."
    )

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "original_feature": encoded_feature_mapping,
    "gain_importance": gain_importances,
    "split_importance": split_importances
})

# Aggregate encoded categorical features into original features
importance_df = importance_df.groupby(
    "original_feature",
    as_index=False
).sum()

# Calculate percentage of total importance
importance_df["gain_percentage"] = (
    importance_df["gain_importance"]
    / importance_df["gain_importance"].sum()
) * 100

importance_df["split_percentage"] = (
    importance_df["split_importance"]
    / importance_df["split_importance"].sum()
) * 100

# Sort by gain importance
importance_df = importance_df.sort_values(
    by="gain_importance",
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

report.append("LIGHTGBM BUILT-IN FEATURE IMPORTANCE")
report.append("=" * 55)
report.append("")
report.append("Model: Final LightGBM Classifier")
report.append("Importance methods: Gain and Split")
report.append("Primary ranking: Gain")
report.append("Categorical features: Aggregated by original feature")
report.append("")

report.append("FEATURE IMPORTANCE DEFINITIONS")
report.append("-" * 55)
report.append(
    "Gain importance: Total improvement in the model's objective "
    "function from splits using a feature."
)
report.append(
    "Split importance: Number of times a feature is used to split "
    "the data across all trees."
)
report.append("")

report.append("FEATURE IMPORTANCE RANKINGS")
report.append("-" * 55)

for _, row in importance_df.iterrows():
    report.append(
        f"{int(row['rank']):>3}. {row['original_feature']}"
    )
    report.append(
        f"     Gain: {row['gain_importance']:,.2f} "
        f"({row['gain_percentage']:.2f}%)"
    )
    report.append(
        f"     Splits: {row['split_importance']:,.0f} "
        f"({row['split_percentage']:.2f}%)"
    )
    report.append("")

report_text = "\n".join(report)

# Save results report
with open(
    "results/feature_importance_final_model/lightgbm_builtin_importance.txt",
    "w"
) as file:
    file.write(report_text)

# Display top 20 features by gain
top_features = importance_df.head(20).copy()

# Create gain importance chart
plt.figure(figsize=(12, 8))

plt.barh(
    top_features["original_feature"],
    top_features["gain_importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Total Gain Importance")
plt.ylabel("Feature")
plt.title("LightGBM Built-in Feature Importance (Gain)")

plt.tight_layout()

plt.savefig(
    "results/feature_importance_final_model/lightgbm_builtin_gain_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Create split importance chart
top_features_split = importance_df.sort_values(
    by="split_importance",
    ascending=False
).head(20)

plt.figure(figsize=(12, 8))

plt.barh(
    top_features_split["original_feature"],
    top_features_split["split_importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Number of Splits")
plt.ylabel("Feature")
plt.title("LightGBM Built-in Feature Importance (Split)")

plt.tight_layout()

plt.savefig(
    "results/feature_importance_final_model/lightgbm_builtin_split_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()