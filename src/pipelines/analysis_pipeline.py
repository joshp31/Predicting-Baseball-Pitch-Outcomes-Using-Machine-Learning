try:
    from .pipeline_runner import run_pipeline
except ImportError:
    from pipeline_runner import run_pipeline


PIPELINE_STEPS = [
    "src/data_engineering/data_ingestion.py",
    "src/data_engineering/bronze_to_silver.py",
    "src/data_engineering/silver_to_gold_model_1.py",
    "src/data_engineering/silver_to_gold_model_2.py",
    "src/data_engineering/silver_to_gold_model_3.py",
    "src/data_engineering/silver_to_gold_model_4.py",
    "src/data_engineering/silver_to_gold_model_5.py",
    "src/model_1/analysis.py",
    "src/model_2/analysis.py",
    "src/model_3/analysis.py",
    "src/model_4/analysis.py",
    "src/model_5/analysis.py",
]


def main():
    run_pipeline("Run-expectancy analysis pipeline", PIPELINE_STEPS)


if __name__ == "__main__":
    main()
