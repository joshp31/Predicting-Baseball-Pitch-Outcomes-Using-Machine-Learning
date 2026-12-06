try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/eda/eda.py",
    "src/data_engineering/gold_ml_classification.py",
    "src/data_engineering/train_test_split_classification.py",
    "src/data_engineering/silver_to_gold_clustering.py",
    "src/data_engineering/silver_to_gold_model_1.py",
    "src/data_engineering/silver_to_gold_model_2.py",
    "src/data_engineering/silver_to_gold_model_3.py",
    "src/data_engineering/silver_to_gold_model_4.py",
    "src/data_engineering/silver_to_gold_model_5.py",
    "src/ml_classification_model/logistic_regression.py",
    "src/ml_classification_model/elastic_net.py",
    "src/ml_classification_model/random_forest.py",
    "src/ml_classification_model/gradient_boosting.py",
    "src/ml_classification_model/hist_gradient_boosting.py",
    "src/ml_classification_model/xg_boost.py",
    "src/ml_classification_model/light_gbm.py",
    "src/ml_classification_model/neural_network.py",
    "src/ml_classification_model/svc.py",
    "src/hyperparameter_tuning/hyperparameter_tuning_light_gbm.py",
    "src/hyperparameter_tuning/hyperparameter_tuning_nn.py",
    "src/threshold_tuning/threshold_tuning.py",
    "src/final_model/light_gbm_final_test.py",
    "src/feature_importance_final_model/light_gbm_builtin_importance.py",
    "src/feature_importance_final_model/light_gbm_permutation_importance.py",
    "src/feature_importance_final_model/light_gbm_shap_importance.py",
    "src/clustering/kmeans.py",
    "src/clustering/gmm.py",
    "src/clustering/dbscan.py",
    "src/model_1/analysis.py",
    "src/model_2/analysis.py",
    "src/model_3/analysis.py",
    "src/model_4/analysis.py",
    "src/model_5/analysis.py",
]


def main():
    run_pipeline("Total project pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
