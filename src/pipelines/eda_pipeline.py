try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/eda/eda.py",
]


def main():
    run_pipeline("EDA pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
