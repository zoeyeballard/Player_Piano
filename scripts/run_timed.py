"""Run one reproduction command and print its wall-clock duration."""

import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        raise SystemExit("Usage: run_timed.py <label> -- <command> [args...]")
    label = sys.argv[1]
    command = sys.argv[3:]
    started = time.perf_counter()
    print(f"[{label}] started", flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - started
    print(f"[{label}] elapsed_seconds={elapsed:.2f}", flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
