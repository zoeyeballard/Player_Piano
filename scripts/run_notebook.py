"""Build and execute the Zoey notebook, then refresh report notes."""

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMMANDS = (
    [sys.executable, "scripts/build_zoey_notebook.py"],
    [
        sys.executable,
        "-m",
        "jupyter",
        "nbconvert",
        "--execute",
        "--to",
        "notebook",
        "--inplace",
        "notebooks/zoey_model_tuning.ipynb",
    ],
    [sys.executable, "scripts/build_zoey_notes.py"],
)


def main():
    for command in COMMANDS:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
