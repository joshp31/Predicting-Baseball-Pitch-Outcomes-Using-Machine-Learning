try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/hyperparameter_tuning/hyperparameter_tuning_light_gbm.py",
    "src/hyperparameter_tuning/hyperparameter_tuning_nn.py",
]


def main():
    run_pipeline("Hyperparameter tuning pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
