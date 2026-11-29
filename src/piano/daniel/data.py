from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from piano.config import (
    ARTIFACT_DIR,
    COLS,
    EDUCATION_ORDER,
    N_FOLDS,
    RAW_DIR,
    SEED,
    TAB_FEATURES,
    TEST_SIZE,
)

RAW_FILENAME = "AI_Impact_on_Jobs_2030.csv"
KAGGLE_DATASET = "khushikyad001/ai-impact-on-jobs-2030"
SPLITS_PATH = ARTIFACT_DIR / "splits.json"
RISK_ORDER = ["Low", "Medium", "High"]


@dataclass
class Fold:
    train_idx: np.ndarray  # row_ids
    val_idx: np.ndarray  # row_ids


@dataclass
class Splits:
    test_idx: np.ndarray  # row_ids, ~20%
    folds: list[Fold]  # n_folds folds over the remaining ~80%
    seed: int
    fingerprint: str  # first 12 hex chars of sha256 over the sorted ids

    @property
    def train_pool_idx(self) -> np.ndarray:
        """All non-test row_ids (the 80% used for cross-validation and final fit)."""
        return np.sort(np.concatenate([self.folds[0].train_idx, self.folds[0].val_idx]))


def _raw_path() -> Path:
    path = RAW_DIR / RAW_FILENAME
    if path.exists():
        return path
    try:
        import kagglehub

        downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        matches = sorted(downloaded.rglob("*.csv"))
        if matches:
            return matches[0]
    except Exception as exc:  # pragma: no cover - network dependent
        raise FileNotFoundError(
            f"{path} not found and the Kaggle download failed ({exc}). "
            f"Download '{KAGGLE_DATASET}' and place the CSV at {path}."
        ) from exc
    raise FileNotFoundError(f"{path} not found.")


def load_raw() -> pd.DataFrame:
    """Raw CSV with a ``row_id`` column added (position in the file)."""
    df = pd.read_csv(_raw_path())
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def load_clean() -> pd.DataFrame:
    df = load_raw()

    text_cols = [COLS["job_title"], COLS["education"], COLS["risk_category"]]
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip().astype(object)

    numeric_cols = [c for c in TAB_FEATURES if c != COLS["education"]]
    numeric_cols += COLS["skills"] + [COLS["target"]]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    required = TAB_FEATURES + COLS["skills"] + [COLS["target"], COLS["risk_category"]]
    df = df.dropna(subset=required)
    df = df[df[COLS["education"]].isin(EDUCATION_ORDER)]
    df = df[df[COLS["risk_category"]].isin(RISK_ORDER)]
    df = df[df[COLS["target"]].between(0, 1)]

    record_cols = [c for c in df.columns if c != "row_id"]
    df = df.sort_values("row_id").drop_duplicates(subset=record_cols, keep="first")

    return df.reset_index(drop=True)


def rows(df: pd.DataFrame, idx) -> pd.DataFrame:
    """Rows of ``df`` whose row_id is in ``idx``, sorted by row_id."""
    idx = np.asarray(idx)
    out = df[df["row_id"].isin(idx)].sort_values("row_id").reset_index(drop=True)
    if len(out) != len(np.unique(idx)):
        missing = np.setdiff1d(idx, out["row_id"].to_numpy())
        raise KeyError(f"{len(missing)} row_ids not found in df, e.g. {missing[:5].tolist()}")
    return out


def _fingerprint(test_idx: np.ndarray, folds: list[Fold]) -> str:
    """sha256 over the sorted test ids followed by each fold's sorted val ids."""
    h = hashlib.sha256()
    h.update(b"test:" + ",".join(map(str, np.sort(test_idx))).encode())
    for i, fold in enumerate(folds):
        h.update(f"|fold{i}:".encode() + ",".join(map(str, np.sort(fold.val_idx))).encode())
    return h.hexdigest()[:12]


def make_splits(
    df: pd.DataFrame,
    seed: int = SEED,
    test_size: float = TEST_SIZE,
    n_folds: int = N_FOLDS,
) -> Splits:
    df = df.sort_values("row_id").reset_index(drop=True)
    ids = df["row_id"].to_numpy(dtype=np.int64)
    strata = df[COLS["risk_category"]].to_numpy()

    pool_ids, test_ids = train_test_split(
        ids, test_size=test_size, stratify=strata, random_state=seed
    )
    pool_ids = np.sort(pool_ids)
    test_ids = np.sort(test_ids)

    pool_strata = df.set_index("row_id").loc[pool_ids, COLS["risk_category"]].to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [
        Fold(train_idx=np.sort(pool_ids[tr]), val_idx=np.sort(pool_ids[va]))
        for tr, va in skf.split(pool_ids, pool_strata)
    ]

    splits = Splits(
        test_idx=test_ids,
        folds=folds,
        seed=int(seed),
        fingerprint=_fingerprint(test_ids, folds),
    )
    save_splits(splits, n_rows=len(df), test_size=test_size)
    return splits


def save_splits(splits: Splits, path: Path = SPLITS_PATH, **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": splits.seed,
        "fingerprint": splits.fingerprint,
        "n_folds": len(splits.folds),
        "stratify_by": COLS["risk_category"],
        "id_column": "row_id",
        **meta,
        "test_idx": splits.test_idx.astype(int).tolist(),
        "folds": [
            {"train_idx": f.train_idx.astype(int).tolist(), "val_idx": f.val_idx.astype(int).tolist()}
            for f in splits.folds
        ],
    }
    path.write_text(json.dumps(payload))
    return path


def load_splits(path: Path = SPLITS_PATH) -> Splits:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run piano.daniel.data.make_splits(load_clean()) first.")
    payload = json.loads(path.read_text())
    folds = [
        Fold(
            train_idx=np.asarray(f["train_idx"], dtype=np.int64),
            val_idx=np.asarray(f["val_idx"], dtype=np.int64),
        )
        for f in payload["folds"]
    ]
    test_idx = np.asarray(payload["test_idx"], dtype=np.int64)
    fingerprint = _fingerprint(test_idx, folds)
    if fingerprint != payload["fingerprint"]:
        raise ValueError(f"{path} is corrupted: fingerprint {fingerprint} != stored {payload['fingerprint']}")
    return Splits(test_idx=test_idx, folds=folds, seed=int(payload["seed"]), fingerprint=fingerprint)
