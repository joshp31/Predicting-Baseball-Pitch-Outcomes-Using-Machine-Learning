try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/threshold_tuning/threshold_tuning.py",
]


def main():
    run_pipeline("Classification threshold tuning pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
