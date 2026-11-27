# STAND-IN test-set guard (written by Zoey).
"""Guard against accidental held-out test-set access."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from piano.config import ARTIFACT_DIR


class TestSetLocked(Exception):
    pass


def load_test_once(df, splits, confirm_final=False, force=False):
    """Return test rows only after explicit final confirmation."""
    if not confirm_final:
        raise TestSetLocked("Test set access requires confirm_final=True")

    lock_path = ARTIFACT_DIR / "TEST_USED.lock"
    if lock_path.exists() and not force:
        raise TestSetLocked(f"Test set was already accessed: {lock_path}")

    test_rows = df[df["row_id"].isin(set(splits.test_idx.tolist()))].sort_values("row_id")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ARTIFACT_DIR.parents[0],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        commit = "unknown"
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    import inspect
    caller = inspect.stack()[1].filename
    lock_path.write_text(
        json.dumps({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": commit,
            "caller": caller,
        }, indent=2),
        encoding="utf-8",
    )
    return test_rows
