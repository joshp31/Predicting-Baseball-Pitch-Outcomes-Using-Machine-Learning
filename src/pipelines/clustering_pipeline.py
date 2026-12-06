try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/silver_to_gold_clustering.py",
    "src/clustering/kmeans.py",
    "src/clustering/gmm.py",
    "src/clustering/dbscan.py",
]


def main():
    run_pipeline("Clustering pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
