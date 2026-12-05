"""Reproduce all Zoey outputs from a clean generated-artifact state."""

import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
STEPS = (
    ("clean", [PYTHON, "scripts/clean_zoey_artifacts.py"]),
    ("test", [PYTHON, "-m", "pytest", "tests/contract", "tests/zoey", "-q"]),
    ("svr", [PYTHON, "-m", "piano.zoey.svr_search"]),
    ("cnn_tune", [PYTHON, "-m", "piano.zoey.lr_sweep"]),
    ("mlp_tune", [PYTHON, "-m", "piano.zoey.matched_tuning"]),
    ("oof", [PYTHON, "-m", "piano.zoey.oof_compare"]),
    ("neural_compare", [PYTHON, "-m", "piano.zoey.compare_neural"]),
    ("final_fit", [PYTHON, "-m", "piano.zoey.final_fit"]),
    ("notebook", [PYTHON, "scripts/run_notebook.py"]),
)


def main():
    all_started = time.perf_counter()
    for label, command in STEPS:
        started = time.perf_counter()
        print(f"[{label}] started", flush=True)
        result = subprocess.run(command, cwd=ROOT, check=False)
        elapsed = time.perf_counter() - started
        print(f"[{label}] elapsed_seconds={elapsed:.2f}", flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
    print(
        f"[all] elapsed_seconds={time.perf_counter() - all_started:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
