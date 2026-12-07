# Cline prompt: final notebook fix and verification (Player Piano, COSC 3337)

Paste everything below the line into Cline. Deadline: Sun Dec 6, 2026, 11:59 PM.

---

You are finishing the code for a COSC 3337 term project ("Player Piano": predicting `Automation_Probability_2030` with RBF/linear SVR and an MLP). The deliverable is three Jupyter notebooks, submitted as `.ipynb` files **with all outputs saved**:

- `01_data_splits_and_signal_diagnostics.ipynb`
- `02_models_and_cv_tuning.ipynb`
- `03_final_evaluation.ipynb`

The course rubric grades: methods and implementation (25), evaluation and experimental design (20), results/interpretation/limitations (20), reproducibility (10). Grades reward honest reporting, not high accuracy. The instructions require: preprocessing fit on training data only, validation or CV for model selection, the test set reserved for final evaluation, the same partitions for both methods, and notebooks that contain all printed numbers, results, and figures.

## Hard rules (do not break these)

1. **Do not change any model result.** The numbers in "Reference values" below are what the team report cites. If a rerun differs by more than the stated tolerance, STOP and report the difference; do not "fix" it by editing numbers or seeds.
2. **Do not touch the test set** anywhere except notebook 03, and only after its TestGuard/unlock cell. Do not use test data for any selection, tuning, plotting choice, or threshold.
3. **Do not change hyperparameters, splits (seed 42, 80/20 stratified by risk category), fold structure, the fingerprint `ac599db668cc`, or the fixed feature-column order** in notebook 03.
4. **No CNN anywhere.** The CNN was dropped. `grep -ri "cnn\|conv1d"` over the notebooks must return nothing (a one-sentence deviation note in markdown is allowed only if it already exists).
5. Do not import from a local `piano` package; notebooks must be self-contained and run with only the dataset CSV plus standard libraries (numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, torch).
6. Wording rules in markdown cells: the test set was "never used for model or hyperparameter selection" and is "scored in the main run and re-scored in notebook 03" (never "scored once", "one-shot", or "touched once"); say "negligible signal", not "no signal"; the Job_Title analysis is "post hoc, CV-only"; the data are simulated, so make no real-world claims.

## Task A: fix notebook 01 (known problems)

1. Execution counts are out of order (1, 13, 3, 4, ...). Cause: a cell was re-run out of order. Fix by running Kernel > Restart & Run All so counts are exactly 1..N in order, with no errors. Confirm programmatically that the counts of code cells are `1..N` sequential.
2. Make sure the first code cell sets all random seeds and prints versions; the notebook must run top to bottom without manual steps.
3. Keep the outputs the report cites (see reference values). Keep the labels `[POOL, diagnostic]`, `[CV OOF]` on every printed table/figure title.
4. Confirm the Job_Title block prints that it is post hoc and CV-only and "does not replace the registered feature comparison".

## Task B: fix figures (notebooks 02 and 03)

1. `cv_rmse_dotplot.png` (notebook 02) and `test_rmse_dotplot.png` (notebook 03) are unreadable: the x-axis starts at 0, so everything sits on one line. Set a zoomed x-range around the data (CV about 0.2472 to 0.2488; test about 0.2484 to 0.2520), plain tick labels (no offset notation), and integer y ticks 0..4 for MLP seeds. Move the legend below the axes so it hides no points. Do not change any plotted values.
2. In `oof_bootstrap.png` and `final_test_bootstrap.png`, make y ticks integers 0..4 (currently 0.5 steps) and keep a vertical zero line.
3. All figures: axis labels, titles with the split tag (`[CV OOF]`, `[TEST]`, `[POOL, diagnostic]`), `dpi=300`, saved to `report_figures/`. The set must be: `skill_correlations`, `target_distribution`, `permutation_baselines`, `cv_rmse_dotplot`, `oof_bootstrap`, `mlp_learning_curve` (02), `test_rmse_dotplot`, `final_test_bootstrap`, `test_residual_analysis`. Make sure `mlp_learning_curve.png` is actually displayed as a notebook output (in FULL mode or from recorded data) and saved.

## Task C: small additions (no change to results)

1. Notebook 02: print the per-fold baseline table (`baseline_fold_table`) and the fold-mean RMSE (sd across folds) for the baseline, RBF SVR, linear SVR, and MLP in one summary table (the report currently shows "n/a" for the baseline).
2. Notebook 03: below the residual analysis, add a markdown note that the residual table of largest test errors was used for description only and that no model or hyperparameter was changed because of it.
3. Add a short markdown "How to run" cell at the top of each notebook: dataset location (`data/raw` beside the notebooks), `MODE` environment variable (`FAST` default, `FULL` reruns reduced tuning), expected run times (FAST about 2, 4, 1.5 minutes), and the order 01, 02, 03.
4. Ship `requirements_notebooks.txt` with pinned versions that match the printed versions (Python 3.12.10, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, SciPy 1.18.1, PyTorch 2.15.0 CPU) and a `results/` folder with the recorded tuning CSVs (`svr_cv_results.csv`, `mlp_lr_cv_results.csv`, `mlp_arch_cv_results.csv`, `mlp_wd_cv_results.csv`).

## Task D: verification suite (write `verify_submission.py` and run it)

The script must exit non-zero on any failure and print a PASS/FAIL table.

**Structure checks (all three notebooks):**
- Valid JSON; nbformat loads.
- Every code cell has an output where it should; zero error outputs.
- Execution counts sequential 1..N.
- No absolute local paths (`/Users/`, `C:\`, `/home/`) in sources or outputs.
- No `piano` imports; no CNN/Conv1d text; none of "scored once", "one-shot", "exactly once", "only once".
- The notebook runs end to end in FAST mode via `jupyter nbconvert --to notebook --execute` (MODE=FAST) on a clean copy, with a timeout, and the re-executed outputs match the saved ones for every reference value below.
- File size: each notebook under about 25 MB.

**Leakage and protocol checks (grep and runtime asserts):**
- Test rows are never read in 01 or 02 (assert the test indices are not used in any fit/transform/score call in those notebooks).
- Standardization and ordinal encoding are fit on training rows only (per fold in CV; on the 2,400-row pool for final models).
- `Risk_Category` and `Job_Title` are not in the feature matrix of the registered models (feature count is 15).
- Split sizes: 3000 rows, pool 2400, test 600, 5 folds of 1920/480, fingerprint `ac599db668cc`.
- TestGuard cell in 03 exists and precedes any test scoring.
- MLP seeds exactly 0..4; SVR deterministic.

**Reference values (tolerance 1e-6 unless noted):**

| Quantity | Value |
|---|---|
| CV baseline RMSE / MAE / R² | 0.247621 / 0.209313 / -0.000217 |
| CV RBF SVR RMSE / MAE / R² | 0.247385 / 0.209055 / 0.001682 |
| CV linear SVR RMSE / MAE / R² | 0.248449 / 0.209350 / -0.006920 |
| CV MLP seed RMSEs (0..4) | 0.247407, 0.247539, 0.247739, 0.247866, 0.247643 |
| CV MLP mean RMSE; seed sd | 0.247639; 0.000177 |
| Fold-mean CV RMSE (sd): RBF / linear / MLP | 0.247380 (0.001905) / 0.248438 (0.002649) / about 0.24763 (about 0.0019) |
| CV bootstrap SVR - MLP, intervals excluding 0 | 1 of 5 (seed 3: -0.000481, [-0.000809, -0.000136]); bootstrap tolerance 1e-5 |
| Test baseline RMSE / MAE / R² | 0.248824 / 0.212698 / -0.000058 |
| Test RBF SVR | 0.249863 / 0.213469 / -0.008430 |
| Test linear SVR | 0.251644 / 0.214516 / -0.022854 |
| Test MLP mean | 0.250095 / 0.213841 / -0.010300 (RMSE sd 0.000121) |
| Test bootstrap diffs seeds 0..4 | -0.000369, -0.000193, -0.000302, -0.000244, -0.000050; 0 of 5 exclude 0 |
| RBF test prediction range / sd | 0.4702 to 0.5392 / 0.01136 |
| Residual means High / Low / Medium | +0.3319 / -0.3249 / -0.0044 |
| High-risk quartile test RMSE | 0.333353 |
| Mean abs skill correlation Pearson / Spearman | 0.017750 / 0.017818 |
| Max feature correlation | 0.045076 (Skill_1), 0.042915 (Tech_Growth_Factor) |
| Permutation p-values | RBF 0.020 (0/50), MLP 0.091 (0/10) |
| RF / GB CV R² (numeric only) | -0.015765 / -0.019649 |
| Job_Title eta², F, within-title SD, overall SD | 0.857520, 753.898, 0.093850, 0.247645 |
| With Job_Title CV RMSE / R²: RBF SVR, RF, GB | 0.168567/0.536291, 0.106906/0.813441, 0.103216/0.826095 |

**Independent re-computation (do these in the script from raw data, not by reading notebook outputs):**
1. Recompute the training-mean baseline test RMSE, MAE, R² using the pool mean (0.501125) on the 600 test rows.
2. Refit the RBF SVR (C=0.31622776601683794, epsilon=0.0075, gamma=0.0001) on the pool with the standard preprocessing and recompute its test RMSE; it must match 0.249863.
3. Recompute the 5-fold CV baseline RMSE with per-fold training means and confirm 0.247621 pooled.
4. Recompute the Job_Title eta-squared with a one-way ANOVA on the pool and confirm 0.8575.
5. Confirm reported R² uses the same convention everywhere (1 - SSE/SST against the evaluation set's own mean) and that the baseline's R² is about 0.

**Report cross-check:** parse `Project_Piano_Final_Report.docx` (if present) and flag any number in its tables (Tables 3, 4, 5) or text that does not appear in the notebook outputs.

## Task E: deliverables and final report to me

1. Overwrite the three notebooks (saved with outputs), the `report_figures/` PNGs, `requirements_notebooks.txt`, `results/`, and `verify_submission.py`.
2. Produce `VERIFICATION.md`: a PASS/FAIL table for every check above, the exact commands used, any value that moved (with before/after), and anything you could not verify.
3. Do not commit or push. Do not delete anything; if a file must be replaced, keep the old one as `*.bak`.
4. If any FAIL remains, list it first and propose a minimal fix; do not silently work around it.

Work in this order: A, B, C, then run D, then write E. Stop and ask me before changing anything that alters a number.