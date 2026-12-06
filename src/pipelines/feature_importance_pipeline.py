try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/final_model/light_gbm_final_test.py",
    "src/feature_importance_final_model/light_gbm_builtin_importance.py",
    "src/feature_importance_final_model/light_gbm_permutation_importance.py",
    "src/feature_importance_final_model/light_gbm_shap_importance.py",
]


def main():
    run_pipeline("Final model feature-importance pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
