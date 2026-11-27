from pathlib import Path

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"

COLS = None
