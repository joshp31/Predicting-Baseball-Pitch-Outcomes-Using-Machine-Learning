from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def run_pipeline(name, steps):
    print(f"\n=== Starting {name} ===", flush=True)

    for step in steps:
        step_path = Path(step)
        print(f"\n--- Running {step_path} ---", flush=True)
        subprocess.run(
            [sys.executable, str(REPOSITORY_ROOT / step_path)],
            cwd=REPOSITORY_ROOT,
            check=True,
        )

    print(f"\n=== {name} complete ===", flush=True)
