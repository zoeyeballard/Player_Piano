# Player Piano

This project analyzes the simulated `Automation_Probability_2030` target in the Kaggle
"AI Impact on Jobs 2030" dataset. The current submission notebooks use RBF/linear SVR
and a feedforward MLP. **CNN is not used in the current submission notebooks.** Older CNN
artifacts remain in `artifacts/` as historical provenance and are not report results.

The conclusions describe model behavior on simulated data, not predictions about real
occupations.

## Submission notebooks

Run the notebooks in this order from `notebooks/submission/`:

1. `01_data_splits_and_signal_diagnostics.ipynb` — Daniel owns data cleaning, the fixed
   split, signal checks, and pool-only diagnostics. Typical FAST runtime: about 2 minutes.
2. `02_models_and_cv_tuning.ipynb` — Zoey owns frozen SVR/MLP configurations, five-fold
   CV, and OOF comparisons. FAST uses the selected settings and skips broad tuning.
   Typical FAST runtime: about 5 minutes.
3. `03_final_evaluation.ipynb` — Hussain owns frozen metrics, bootstrap comparisons, and
   residual analysis. Typical runtime: about 1 minute.

On the Phase 3 clean environment, the latest measured FAST runtimes were 120.31, 248.42, and
76.52 seconds, respectively (about 7.4 minutes total). FAST runs the fixed diagnostics
and selected configurations. FULL enables broader tuning sweeps and may take much longer;
the notebooks print their approximate budget.

The notebook results and verification are linked from [REPORT_NUMBERS.md](REPORT_NUMBERS.md),
[FIGURES.md](FIGURES.md), and [NOTEBOOK_VERIFICATION.md](NOTEBOOK_VERIFICATION.md).
`report_numbers.json` records each report quantity with its split label and source cell.
**Do not copy or edit report numbers by hand.**

## Setup and data

Use Python 3.12.10 and the pinned notebook environment:

```powershell
python -m pip install -r requirements_notebooks.txt
$env:MODE = "FAST"
jupyter lab
```

The notebooks first look for `AI_Impact_on_Jobs_2030.csv` in the notebook directory or
`data/raw/`. The preferred repository location is
`data/raw/AI_Impact_on_Jobs_2030.csv`. If the file is absent, the setup cell can use
KaggleHub to download `khushikyad001/ai-impact-on-jobs-2030`; configure Kaggle access
before relying on that fallback.

The cleaned data has 3,000 rows, with a fixed 2,400-row training pool and 600-row held-out
set (fingerprint `ac599db668cc`). Preprocessing and CV are pool-only. The final notebook
uses an explicit test unlock after the configurations are frozen. The test set was scored
in the main run and re-scored in reproductions; it was never used
for model selection. Treat the current metrics as reproduction-validated, not as an
independent one-shot estimate.

## Repository checks

```powershell
# Only regenerate sources if you intentionally changed the notebook builder.
python scripts/build_submission_notebooks.py
# Run all cells in notebooks 01, 02, and 03 in order in Jupyter first.
python scripts/export_report_numbers.py
python scripts/verify_notebooks.py
python -m pytest tests/contract -q
```

`scripts/build_submission_notebooks.py` regenerates the submission notebook sources.
Each notebook writes its computed numbers to `report_numbers.json` when run;
`scripts/export_report_numbers.py` renders the report tables from that JSON.
`scripts/verify_notebooks.py` validates saved notebook outputs against repository
references without running notebooks or reading test rows. The active
`notebooks/evaluation.ipynb` is a collaborator work-in-progress and is not the canonical
submission notebook.
