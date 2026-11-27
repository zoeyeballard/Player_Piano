# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Cleaned data and stable stratified splits."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from piano.config import (
    ARTIFACT_DIR,
    COLS,
    EDUCATION_ORDER,
    RAW_DIR,
    SEED,
)

_warning_printed = False


@dataclass
class Fold:
    train_idx: np.ndarray
    val_idx: np.ndarray


@dataclass
class Splits:
    test_idx: np.ndarray
    folds: list[Fold]
    seed: int
    fingerprint: str


def load_clean() -> pd.DataFrame:
    """Load the raw CSV and add a stable integer row_id."""
    global _warning_printed
    if not _warning_printed:
        print("[STAND-IN] using stand-in pipeline")
        _warning_printed = True
    csv_files = list(RAW_DIR.glob("*.csv"))
    if len(csv_files) != 1:
        raise RuntimeError(f"Expected exactly one raw CSV, found {len(csv_files)}")
    df = pd.read_csv(csv_files[0]).copy()
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))

    original_rows = len(df)
    missing_before = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()
    if len(df) != original_rows:
        df["row_id"] = np.arange(len(df), dtype=np.int64)

    for column in COLS["skills"] + [COLS["target"], COLS["ai_exposure"], COLS["tech_growth"]]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    for column in [COLS["salary"], COLS["experience"]]:
        df[column] = pd.to_numeric(df[column], errors="raise")
    df[COLS["education"]] = df[COLS["education"]].astype(str).str.strip()

    target = df[COLS["target"]]
    target_min, target_max = float(target.min()), float(target.max())
    if target_min < 0 or target_max > 1:
        raise ValueError(f"Target outside [0, 1]: [{target_min}, {target_max}]")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = (
        "# Cleaning Report\n\n"
        f"- Original rows: {original_rows}\n"
        f"- Missing values before cleaning: {missing_before}\n"
        f"- Duplicate rows removed: {duplicate_count}\n"
        f"- Rows after cleaning: {len(df)}\n"
        f"- Education ordinal order: {' < '.join(EDUCATION_ORDER)}\n"
        "- Categorical values were trimmed only; no categories were dropped or silently recoded.\n"
        "- Numeric columns were validated; no target rescaling was needed.\n"
    )
    (ARTIFACT_DIR / "cleaning_report.md").write_text(report, encoding="utf-8")
    return df


def make_splits(
    df,
    seed=SEED,
    test_size=0.2,
    n_folds=5,
) -> Splits:
    """Create stable stratified test and cross-validation splits."""
    if len(df) == 0:
        raise ValueError("Cannot split an empty frame")
    counts = df[COLS["risk_category"]].value_counts()
    if int(counts.min()) < 10:
        print(f"[WARNING] risk category with fewer than 10 rows: {counts.to_dict()}")

    train_pool, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=df[COLS["risk_category"]],
    )
    test_idx = test["row_id"].to_numpy(dtype=np.int64)
    pool_ids = train_pool["row_id"].to_numpy(dtype=np.int64)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    pool_df = df[df["row_id"].isin(pool_ids)]
    folds = []
    for train_local, val_local in skf.split(
        pool_df,
        pool_df[COLS["risk_category"]],
    ):
        train_idx = pool_df.iloc[train_local]["row_id"].to_numpy(dtype=np.int64)
        val_idx = pool_df.iloc[val_local]["row_id"].to_numpy(dtype=np.int64)
        folds.append(Fold(train_idx=train_idx, val_idx=val_idx))

    fingerprint_payload = {
        "test_idx": sorted(int(x) for x in test_idx),
        "folds": [
            {
                "train_idx": sorted(int(x) for x in fold.train_idx),
                "val_idx": sorted(int(x) for x in fold.val_idx),
            }
            for fold in folds
        ],
    }
    encoded = json.dumps(fingerprint_payload, sort_keys=True).encode("utf-8")
    fingerprint = hashlib.sha256(encoded).hexdigest()[:12]

    splits = Splits(
        test_idx=np.sort(test_idx).astype(np.int64),
        folds=folds,
        seed=seed,
        fingerprint=fingerprint,
    )
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "test_idx": splits.test_idx.tolist(),
        "folds": [
            {"train_idx": fold.train_idx.tolist(), "val_idx": fold.val_idx.tolist()}
            for fold in folds
        ],
        "seed": seed,
        "fingerprint": fingerprint,
    }
    (ARTIFACT_DIR / "splits.json").write_text(
        json.dumps(artifact, indent=2),
        encoding="utf-8",
    )
    print(f"[STAND-IN] split fingerprint={fingerprint}")
    return splits


def load_splits() -> Splits:
    """Load split row IDs from the saved JSON artifact."""
    path = ARTIFACT_DIR / "splits.json"
    if not path.exists():
        raise FileNotFoundError(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    folds = [
        Fold(
            train_idx=np.asarray(item["train_idx"], dtype=np.int64),
            val_idx=np.asarray(item["val_idx"], dtype=np.int64),
        )
        for item in artifact["folds"]
    ]
    return Splits(
        test_idx=np.asarray(artifact["test_idx"], dtype=np.int64),
        folds=folds,
        seed=int(artifact["seed"]),
        fingerprint=str(artifact["fingerprint"]),
    )


def rows(df, idx) -> pd.DataFrame:
    """Select and sort rows by stable row_id values."""
    wanted = set(np.asarray(idx).tolist())
    return df[df["row_id"].isin(wanted)].sort_values("row_id").reset_index(drop=True)
