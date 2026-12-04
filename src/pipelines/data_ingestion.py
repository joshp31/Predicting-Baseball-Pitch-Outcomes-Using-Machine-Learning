from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_STEPS = [
    Path("src/data_engineering/data_ingestion.py"),
    Path("src/data_engineering/bronze_to_silver.py"),
    Path("src/data_engineering/gold_ml_classification.py"),
    Path("src/data_engineering/train_test_split_classification.py"),
    Path("src/data_engineering/silver_to_gold_clustering.py"),
    Path("src/data_engineering/silver_to_gold_model_1.py"),
    Path("src/data_engineering/silver_to_gold_model_2.py"),
    Path("src/data_engineering/silver_to_gold_model_3.py"),
    Path("src/data_engineering/silver_to_gold_model_4.py"),
    Path("src/data_engineering/silver_to_gold_model_5.py"),
]


def main():
    for step in PIPELINE_STEPS:
        print(f"\n=== Running {step} ===", flush=True)
        subprocess.run(
            [sys.executable, str(REPOSITORY_ROOT / step)],
            cwd=REPOSITORY_ROOT,
            check=True,
        )

    print("\nData engineering pipeline complete.", flush=True)


if __name__ == "__main__":
    main()