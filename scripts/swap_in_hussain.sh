#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" || -z "${1:-}" ]]; then
  echo "Usage: scripts/swap_in_hussain.sh <git-ref>"
  echo "  Requires a clean working tree and swaps in src/piano/hussain artifacts/hussain."
  exit 0
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Refusing to swap: working tree is dirty. Commit or stash changes first."
  exit 1
fi

git_ref="$1"
git checkout "$git_ref" -- src/piano/hussain artifacts/hussain

python -m pytest tests/contract/test_hussain_contract.py -q

python - <<'PY'
import piano.hussain as hussain
print(f"Evaluation STAND_IN: {hussain.EVALUATION_STAND_IN}")
print(f"Analysis STAND_IN: {hussain.ANALYSIS_STAND_IN}")
print(f"Metrics STAND_IN: {hussain.METRICS_STAND_IN}")
print(f"Legacy ConvBranch STAND_IN: {hussain.CONV_BRANCH_STAND_IN}")
print("Reminder: re-run make all because Hussain results may have changed.")
PY
