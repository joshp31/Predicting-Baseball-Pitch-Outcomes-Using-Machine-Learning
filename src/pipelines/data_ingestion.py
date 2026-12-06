try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/data_engineering/silver_to_gold_clustering.py",
    "src/data_engineering/silver_to_gold_model_1.py",
    "src/data_engineering/silver_to_gold_model_2.py",
    "src/data_engineering/silver_to_gold_model_3.py",
    "src/data_engineering/silver_to_gold_model_4.py",
    "src/data_engineering/silver_to_gold_model_5.py",
]


def main():
    run_pipeline("Data ingestion and engineering pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()