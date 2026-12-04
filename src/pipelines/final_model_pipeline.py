from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_STEPS = [
    Path("src/data_engineering/data_ingestion.py"),
    Path("src/data_engineering/bronze_to_silver.py"),
    Path("src/data_engineering/gold_ml_classification.py"),
    Path("src/data_engineering/train_test_split_classification.py"),
    Path("src/hyperparameter_tuning/hyperparameter_tuning_light_gbm.py"),
    Path("src/threshold_tuning/threshold_tuning.py"),
    Path("src/final_model/light_gbm_final_test.py"),
]

def main():
    for step in PIPELINE_STEPS:
        print(f"\n=== Running {step} ===", flush=True)
        subprocess.run(
            [sys.executable, str(REPOSITORY_ROOT / step)],
            cwd=REPOSITORY_ROOT,
            check=True,
        )

    print(
        "\nPipeline complete. The tuned LightGBM model and test report "
        "are in results/final_model/.",
        flush=True,
    )

if __name__ == "__main__":
    main()