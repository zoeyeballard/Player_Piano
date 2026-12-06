# Daniel Pipeline Swap Guide

## Daniel's implementation

Daniel's code must live in `src/piano/daniel/` and expose the interface in `CONTRACT.md`.
If his module names differ, re-export the contract in `src/piano/daniel/__init__.py` or use
a thin `adapter.py`.

Daniel must write `artifacts/splits.json` in the split artifact format used by the contract.
The stand-in fingerprint is `5058ce5ca3d6`. If Daniel's fingerprint differs, Daniel's split
wins and every teammate must regenerate Part 2 results.

## Swap in Daniel's real code

1. Daniel pushes a branch named `daniel/real`.
2. Commit or stash local changes.
3. Run `scripts/swap_in_daniel.sh daniel/real`.
4. The script refuses dirty trees, swaps the pipeline and split artifact, runs contract tests,
   and reports the new fingerprint and `STAND_IN` value.
5. If tests fail, each failing test name identifies the contract item that differs.

## Go back to the stand-in

Run:

```bash
git checkout daniel/stand-in -- src/piano/daniel artifacts/splits.json
python -m pytest tests/contract -q
```

## Hussain implementation status

Hussain's evaluation and analysis implementations are integrated in
`src/piano/hussain/evaluation.py` and `analysis.py`. The legacy `metrics.py` and
CNN-only `conv_branch.py` remain explicitly marked stand-ins; the current submission
notebooks do not use CNN.

Hussain pushes branch `hussain/real`, then I run:

```bash
scripts/swap_in_hussain.sh hussain/real
```

The script requires a clean worktree, swaps `src/piano/hussain/` and
`artifacts/hussain/`, runs the Hussain contract tests, prints the evaluation, analysis,
metrics, and legacy convolution status separately, and reminds me to re-run `make all`.
