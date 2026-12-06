try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/ml_classification_model/logistic_regression.py",
    "src/ml_classification_model/elastic_net.py",
    "src/ml_classification_model/random_forest.py",
    "src/ml_classification_model/gradient_boosting.py",
    "src/ml_classification_model/hist_gradient_boosting.py",
    "src/ml_classification_model/xg_boost.py",
    "src/ml_classification_model/light_gbm.py",
    "src/ml_classification_model/neural_network.py",
    "src/ml_classification_model/svc.py",
]


def main():
    run_pipeline("Classification comparison pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
