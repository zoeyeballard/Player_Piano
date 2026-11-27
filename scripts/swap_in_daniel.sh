#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" || -z "${1:-}" ]]; then
  echo "Usage: scripts/swap_in_daniel.sh <git-ref>"
  echo "  Requires a clean working tree and swaps in src/piano/daniel plus artifacts/splits.json."
  exit 0
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Refusing to swap: working tree is dirty. Commit or stash changes first."
  exit 1
fi

git_ref="$1"
git checkout "$git_ref" -- src/piano/daniel artifacts/splits.json

python -m pytest tests/contract -q

python - <<'PY'
import json
from pathlib import Path

import piano.daniel as daniel

artifact = json.loads((Path("artifacts") / "splits.json").read_text(encoding="utf-8"))
print(f"Split fingerprint: {artifact['fingerprint']}")
print(f"STAND_IN: {daniel.STAND_IN}")
print("Reminder: re-run all of Part 2 because the split or implementation may have changed.")
PY
