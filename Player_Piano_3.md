# Project Piano, Part 3: Submission Notebooks, Consistency Audit, and Report Numbers

You are Claude Code, in the repo root for my COSC 3337 term project. Parts 1, 2, and 2a are done: the contract, Daniel's real pipeline (`STAND_IN=False`, split fingerprint `ac599db668cc`), my SVR/CNN/MLP work, the MLP designated under Path A, and a **final held-out test evaluation that has already been run once** (`artifacts/TEST_USED.lock` exists). Hussain's real implementation is **not** merged; his latest work is on branch `hussain/evaluation` (commit `50e882f`).

**What the course requires (from `Term_Project_Instructions.pdf`):** all code must be provided as Python notebook(s) (`.ipynb`) **with all results and outputs saved** (printed numbers, validation results, test results, figures). The report (6 to 8 page PDF) must be detailed enough that a classmate can replicate the results "without guesswork." Grading rewards honest reporting and clear analysis of issues, not high accuracy.

So this file does five things: (1) audit the repo for consistency, (2) run a small set of **signal diagnostics**, (3) build **self-contained submission notebooks**, (4) verify the notebooks against the repo's artifacts, (5) export a single source of truth for the numbers the report will cite.

Execute the phases **in order**. Stop at every `GATE`, report in a few lines, and continue only after I say so.

## Global rules

1. **The test set is already used once. Do not use it again for any decision.** Never call `load_test_once`, never use `force=True`, never delete or edit `artifacts/TEST_USED.lock`. Phase 2 diagnostics use the 80% pool only (CV or pool statistics). The one place test rows are scored is the single frozen-model evaluation section of notebook 03 (Phase 3), which reproduces the already-run evaluation with frozen hyperparameters. No hyperparameter, model, or conclusion may be changed in response to test numbers.
2. **Do not silently change reported results.** If a notebook run produces numbers that differ from the repo's artifacts, report the difference; never edit numbers to match.
3. **No hand-typed numbers in markdown.** Every number in a narrative cell must come from a computed variable (use `display(Markdown(f"..."))` or a printed sentence). This prevents prose that disagrees with outputs.
4. **Every table and figure states which data it comes from:** `[CV OOF, 80% pool]`, `[TEST, 600 rows, single evaluation]`, or `[POOL, diagnostic]`. Training-data "rehearsal" results are **not** included in the submission notebooks.
5. Seeds: `SEED = 42`; neural seeds `(0,1,2,3,4)`. Same split everywhere; assert fingerprint `ac599db668cc`.
6. Do not push. Do not edit `src/piano/daniel/` or the real Hussain code. Preserve untracked user files (tutorials, instructions).
7. Commit after each milestone: `M3.<phase>.<n>: <summary>`. Work on a new branch `notebooks/final` from the current integration branch.
8. Print timings. Flag anything surprising immediately.

---

## Phase 0: Read-only audit

**M0.1 State.** Print `git status`, current branch, `git branch -a`, `git tag`, remotes, and whether `artifacts/TEST_USED.lock` exists (print its contents). Reconcile this with what I believe: integration branch has commit `468134b`, tag `zoey-mlp-v1`; a later merge reached `main` at `b0c279d`. Tell me which branch is the real integration branch now.

**M0.2 Provenance.** Print the stand-in flags (`piano.daniel.STAND_IN`, `piano.hussain.STAND_IN`), `artifacts/zoey/models/manifest.json` (commit, fingerprint, designated neural model, flags), and `artifacts/hussain/final_test/final_test_results.md`. State plainly which code produced the final test numbers (in particular: the CNN's convolution branch and the metrics were the **stand-ins written by Zoey**, not Hussain's).

**M0.3 Table identity check.** For `final_test_results.csv`: reported `R²` must equal `1 - RMSE² / var(y_test)` for every row, with `var(y_test)` implied by the baseline row. (Computed by hand from the numbers I pasted, they agree to about 1e-5, so I expect this to pass; confirm on the real file.) Also confirm the baseline is the **training-pool** mean.

**M0.4 Audit `notebooks/evaluation.ipynb` (Hussain's notebook).** Confirm or refute each issue below against the actual file and artifacts, and report:
1. It imports `piano.*` and reads prebuilt CSVs from `artifacts/`, so it is not self-contained and cannot be replicated by a classmate.
2. The headline tables, bar chart, and bootstrap displayed in it come from the **rehearsal** (the final models scored on **pool/training rows**, optimistic by design), without a prominent banner in the markdown. The rehearsal shows MLP R² of about +0.015 and "4 of 5 bootstrap CIs exclude zero", which **contradicts** the notebook's own conclusion (final test: all CIs contain zero, every model has R² at or below 0).
3. The final bootstrap, per-seed test results, and test-set residual analysis (which exist in `artifacts/hussain/final_test/`) are never displayed; the conclusion cites results the notebook does not show.
4. `final_results.drop(index="CNN Mean", errors="ignore")` removes the CNN row, which has the best neural test RMSE (about 0.24945); the conclusion and objective mention only SVR and MLP.
5. The RMSE bar chart uses `plt.ylim(0.246, 0.250)`, a truncated axis that makes differences of about 0.001 look large.
6. Execution counts skip numbers (1, 5, 6, 7, 8, ... 16), so cells were run out of order or deleted; outputs may not match code.
7. The conclusion says "limited predictive performance"; the table shows no predictive skill (baseline RMSE is lower than every model, all R² negative). Also the markdown explains "positive difference means MLP better" but there is no matching final-test display.
8. The SVR residual analysis uses CV out-of-fold predictions (valid, no test leakage), but the notebook does not say it is not the test set; and risk-category residuals (High about +0.33, Low about -0.33) simply reflect predictions near 0.5 for every row.
Also list any other inconsistencies you find (for example, labels that say "Rehearsal" over content later reused as final).

**GATE 0:** report the branch/state, the provenance answer, the identity check, and your confirmation of each of the 8 audit items. Do not continue until I say so.

---

## Phase 1: Integrate Hussain's work safely (ask before choosing)

**M1.1 Inspect.** `git diff --stat main...hussain/evaluation` (or the correct base). List what is there: metrics, conv branch, analysis helpers, final-eval script, notebook.

**M1.2 Equivalence test for metrics.** If Hussain's `metrics.py` exists, write a test that compares his `rmse/mae/r2/evaluate_all/mean_predictor_baseline/bootstrap_rmse_diff_ci` against the stand-in on synthetic arrays and on the **saved CV out-of-fold predictions** (never test rows). They must agree to 1e-9 (bootstrap: same seed, same intervals). Report the result.

**M1.3 The conv branch needs a decision, not a default.** The frozen final CNN models and the single test evaluation were produced with the **stand-in** conv branch. Swapping in a different conv branch changes the architecture, so the saved CNN weights and the already-evaluated CNN would no longer correspond to the code. Present me with these options and the consequences, and wait:
- **Option 1 (recommended):** keep the stand-in conv branch as the documented final CNN architecture; rename or document it as the final conv branch (authorship stated accurately in the report), merge Hussain's metrics/analysis/evaluation code only if equivalence passes, and leave his conv-branch variant as an unused alternative.
- **Option 2:** adopt his conv branch, retrain the CNN, and treat any new test evaluation as a second use of the test set (disclosed in the report). Not recommended.

**GATE 1:** show the diff summary, the equivalence result, and your recommendation. Wait for my choice. Apply only the chosen option, run `pytest tests/contract -q` and `make test` (or the equivalent `scripts/run_all.py --tests-only` if it exists), and commit.

---

## Phase 2: Signal diagnostics (pool only; CV and statistics)

Purpose: all models score about the same as the mean predictor. The report must explain that, not just state it. Everything here uses the **80% pool** (`pool_df`); test rows are never touched. Label every output `[POOL, diagnostic]` or `[CV OOF]`. Save code as plain functions in a module that will be pasted into the notebooks (Phase 3), and save outputs to `artifacts/diagnostics/`.

**M2.1 Target structure.** Histogram and quantiles of `Automation_Probability_2030`; how the risk category maps to target ranges (print the min/max target per category); counts per category.

**M2.2 Univariate screening.** For each of the 15 features: Pearson and Spearman correlation with the target and mutual information (`mutual_info_regression`, seeded), with a bootstrap 95% CI for each correlation. Report the largest absolute value and whether any CI excludes 0.

**M2.3 Job title as a candidate signal (verify, do not assume).** In the earlier OOF residual table, the worst predictions were Nurse/Doctor/AI Engineer (actual about 0.05) and Security Guard/Retail Worker/Construction Worker (actual about 0.95), which suggests the target may be driven by `Job_Title`, a column the proposal kept out of the features as an "identifier only". Test that:
- Number of distinct titles; target mean and sd per title (table sorted by mean).
- `eta² = SS_between / SS_total` of the target grouped by title on the pool, and a one-way ANOVA F-test.
- Within-title sd versus the overall sd.
Report the number. If eta² is large, say so plainly; if it is near 0, say that too.

**M2.4 Label-permutation baseline.** Using the selected RBF SVR and selected MLP configs, repeat the 5-fold CV 50 times (SVR) and 10 times (MLP, fewer epochs allowed, state what you used) with the **training targets shuffled** within each fold's training set (validation targets unshuffled). Compare the real CV RMSE to the permuted distribution: p-value = fraction of permutations with RMSE at or below the real one. Plot a histogram with the real value marked. This directly answers "is the model learning anything beyond the mean."

**M2.5 Flexible-model sanity check (CV only).** `RandomForestRegressor` and `GradientBoostingRegressor` (modest, seeded settings; no heavy tuning) on the same 15 features, same folds, same per-fold preprocessing. Report CV RMSE, R² versus the mean predictor.

**M2.6 Post-hoc exploratory model (labeled as such).** Same RF/GB (and the selected RBF SVR with one-hot titles) **with Job_Title added**, one-hot encoded with the encoder fit on each fold's training rows only. Report CV RMSE and R². This is **exploratory and post hoc**: it was motivated by looking at residuals after the models were chosen, it is evaluated on CV only, and it does not replace the registered comparison. Do not evaluate it on the test set.

**M2.7 Write `artifacts/diagnostics/SUMMARY.md`:** one table of all numbers plus a 6 to 8 line neutral summary. State what the numbers show and what they do not (these are statements about this simulated dataset).

**GATE 2:** show the summary. I will decide with the team how the post-hoc result is framed in the report.

---

## Phase 3: Self-contained submission notebooks

Build three notebooks in `notebooks/submission/` (sorted run order). They are the **graded code**. Each must run **top to bottom in a fresh Python environment with only common packages** (`numpy pandas scikit-learn scipy matplotlib seaborn torch kagglehub nbformat`), importing **nothing** from `piano`. Copy the necessary logic from `src/piano/` into notebook cells verbatim in behavior (same algorithms, same seeds).

### Shared structure for every notebook

1. **Title, purpose, owner(s), run time estimates, and a "How to run" cell** (environment, data path, `MODE`).
2. **Setup cell (identical across notebooks):** imports, `print` of Python/numpy/sklearn/torch versions, `SEED = 42`, `MODE = "FAST"` (`"FULL"` re-runs every sweep), device selection, relative data path with this lookup order: `./AI_Impact_on_Jobs_2030.csv`, `./data/raw/...csv`, then a guarded `kagglehub.dataset_download("khushikyad001/ai-impact-on-jobs-2030")` with a clear message if it fails. No absolute paths and no credentials anywhere.
3. **Inline data code:** `load_clean`, `make_splits`, `fingerprint`, `Preprocessor`, `compute_skill_order`, `fold_features`. Then `assert fingerprint == "ac599db668cc"`. Also assert that no test row id appears in any fold.
4. **Results cells that print or plot with split labels**, and **verification cells** at the end: a table of "this run" versus "reference value from the full run" with tolerance and PASS/FAIL (reference values are embedded constants taken from the repo's artifacts, with a comment saying where they came from).
5. **Modes:** `FAST` runs frozen hyperparameters (finishes in about 10 minutes or less per notebook on a laptop CPU) and loads the long sweep tables from `results/*.csv` if present (printing a note that they came from the FULL run, with the date); `FULL` re-runs the sweeps. Estimate and print the expected duration of each mode. The full run took about 80 minutes in the repo.
6. **Hygiene:** all code cells executed once in order (execution counts 1..N, no gaps), outputs saved, no warnings flood, figures labeled with titles, axes, units; bar charts start at zero or use dot plots with error bars; no `plt.ylim` truncation that exaggerates differences; every plot with a mean-predictor reference line where appropriate; figures saved to `report_figures/` with stable file names.

### Notebook 01: `01_data_splits_and_signal_diagnostics.ipynb` (Daniel's sections)
Data source and schema; cleaning report with counts; target distribution and risk-category definition; the stratified split and fold table with fingerprint; leakage-safe preprocessing demonstration; skill correlation matrix, clustering order, and mean absolute correlations (expected about 0.020 Pearson and 0.020 Spearman); linear SVR coefficients with per-fold stability; and the Phase 2 diagnostics (M2.1 to M2.6) with the exploratory section clearly separated and labeled post hoc.

### Notebook 02: `02_models_and_cv_tuning.ipynb` (Zoey's sections)
Method descriptions with the final frozen architectures as code (SVR; two-branch CNN with the stand-in conv branch described accurately; MLP); RBF and linear SVR search; CNN learning-rate sweep and epoch selection; MLP stages (learning rate, architecture and dropout, weight decay, epoch); the matched CNN sweep and the tuning-budget table; out-of-fold comparison of mean predictor, linear SVR, RBF SVR, CNN (clustered, natural, shuffled), and MLP with mean and sd over folds and seeds; paired bootstrap on OOF predictions; and the preregistered **decision rule** reproduced from its numbers (`d`, `s`, `k`, `k'`) with the outcome printed by code, not typed.

### Notebook 03: `03_final_evaluation.ipynb` (Hussain's sections)
Metric functions (RMSE, MAE, R², mean-predictor baseline, paired bootstrap CI) with unit tests on tiny arrays; **frozen hyperparameters** as an embedded dictionary (copied from `selected_svr.json`, `selected_cnn.json`, `selected_mlp.json`, with the manifest commit) and an assertion that they match the JSON files if those exist; fit the final models on the 80% pool (MLP and CNN 5 seeds); then a clearly marked **FINAL TEST EVALUATION (single use of the test set)** section. Implement a small `TestGuard` object in the notebook that holds the test rows and raises if accessed before the explicit `UNLOCK_TEST = True` cell, so earlier cells provably never touch them. In that section: metrics for baseline (training-pool mean), RBF SVR, linear SVR, MLP (per seed, mean and sd), and CNN (per seed, mean and sd) **all in the same table**; per-seed paired bootstrap for SVR vs MLP (headline, per the registered rule) and SVR vs CNN and MLP vs CNN (secondary), with "how many of 5 seeds exclude zero"; SVR residual analysis on the test set (residuals vs predicted, histogram, QQ, error by risk category, error by feature quartile, high-risk RMSE, worst predictions with a note that the data is simulated); and a short, computed conclusion. The test set is scored once per run of this notebook; state in a markdown cell that hyperparameters were frozen before this evaluation and that no tuning followed it.

**Notebook 03 replaces `notebooks/evaluation.ipynb`. It must fix every problem confirmed in Phase 0 (M0.4).** Treat this list as acceptance criteria, and print a PASS/FAIL line for each in the final verification cell:
1. *Not self-contained* (audit item 1): no `piano` imports and no reads from `artifacts/`; every function is defined in the notebook and every number is computed in it.
2. *Rehearsal mixed with final results* (item 2): no rehearsal or training-data numbers anywhere. The bootstrap shown is the **final-test** bootstrap, computed in the notebook from the frozen models' test predictions.
3. *Conclusion cites results never displayed* (item 3): every claim in the conclusion is backed by a table or figure in the same notebook (final metrics table, per-seed results, final bootstrap table and plot, test-set residual analysis). The conclusion is built by code from those computed values.
4. *CNN row dropped* (item 4): the metrics table and the bootstrap section include the baseline, RBF SVR, linear SVR, MLP, **and CNN**. The MLP is the registered headline neural model; the CNN is a labeled secondary row, never hidden.
5. *Truncated axis* (item 5): dot plots with error bars (or bars from zero), a horizontal baseline line, and no `ylim` that magnifies differences. Add a plain-language caption: differences are about 0.001 in RMSE against a baseline of about 0.249.
6. *Out-of-order execution* (item 6): restart and run all, sequential execution counts, no deleted cells.
7. *Understated conclusion* (item 7): the computed conclusion states whether any model's RMSE is below the baseline's and whether any R² is positive, and says "no predictive skill beyond the training mean" when that is what the numbers show. It also reports how many of the 5 seeds' bootstrap intervals exclude zero, per comparison.
8. *Residual analysis scope unclear* (item 8): label the residual analysis explicitly as `[TEST]` or `[CV OOF]`. Run it on **both** (test as the assignment requires; OOF as the leakage-free check). Add a note that predictions sit near 0.5 for nearly every row, so the High/Low risk-category residuals mirror the target by construction, and include the range of predictions (min, max, sd) to show it.
Also add: a per-seed table for the MLP and the CNN on the test set (mean and sd), the metric unit tests, and a one-cell comparison of the final-test table against the reference values from `artifacts/hussain/final_test/final_test_results.csv` (embedded as constants, tolerance 1e-6; PASS/FAIL).

### Build and run
- Generate with `nbformat`, execute with `jupyter nbconvert --execute --to notebook --inplace` in a **fresh virtual environment** that has only the packages listed above (this is the "classmate test"), in `FAST` mode, and confirm each notebook finishes without errors. Report wall-clock time per notebook.
- Run `grep -rn "piano\|C:\\\\\|/mnt/\|/home/" notebooks/submission/*.ipynb`; it must find nothing relevant.
- Confirm execution counts are sequential and no cell output is stale.

**GATE 3:** show the three notebooks' cell outlines (markdown headers only), run times, and the PASS/FAIL verification tables.

---

## Phase 4: Verify notebooks against the repo

**M4.1 `scripts/verify_notebooks.py`:** load the executed notebooks, extract `report_numbers` (Phase 5), and compare to `artifacts/` (selected hyperparameters, `neural_comparison.csv`, `decision_outcome.md`, `final_test_results.csv`, `bootstrap` outputs). Tolerances: `1e-6` for deterministic CPU results, `1e-4` if the platform or torch version differs. Write `NOTEBOOK_VERIFICATION.md` listing every compared quantity, both values, and PASS/FAIL.

**M4.2 Cross-notebook consistency:** the same split fingerprint, the same row counts (3000 total, 2400 pool, 600 test), the same selected hyperparameters, and no contradictory statements between notebooks (for example, which model is designated, how many seeds, which baseline). Scan markdown for any digit that does not come from a computed cell.

**M4.3 Test-set integrity statement:** confirm `artifacts/TEST_USED.lock` is unchanged (same hash as in Phase 0) and that no notebook other than 03 contains a cell that reads test rows.

**GATE 4:** show `NOTEBOOK_VERIFICATION.md`. Any FAIL is reported with its cause and not patched silently.

---

## Phase 5: Update repo docs and export the report's source of truth

**M5.1 `report_numbers.json` and `REPORT_NUMBERS.md`.** Each notebook writes the numbers the report will cite into `report_numbers.json` (keys named by section and quantity, each with its split label and source cell). `REPORT_NUMBERS.md` renders them as tables: dataset facts; split sizes and fingerprint; skill correlation; SVR/CNN/MLP selected hyperparameters; CV results; decision quantities; final test table; bootstrap counts; diagnostics. This is the only place report writers copy numbers from.

**M5.2 Figures.** Export every figure the report outline needs to `report_figures/` (PNG, 300 dpi, consistent style, readable at half-column width), with a `FIGURES.md` index listing file, source notebook, and the split label. The outline file `Project_Piano_Report_Outline.txt` lists the intended figures and tables; match it, and tell me anything missing.

**M5.3 Retire stale material.** Replace `notebooks/evaluation.ipynb` and `notebooks/zoey_model_tuning.ipynb` with pointers to the submission notebooks, or move them to `notebooks/archive/` with a one-line note ("repo-dependent, superseded"). Update `README.md` (run order, modes, expected times, how to download the data), `PROPOSAL_DELTA.md` (final numbers from `report_numbers.json`), `ZOEY_PART_NOTES.md`, and fill the remaining placeholders in the two handoff docs. Do not remove any artifact.

**M5.4 Environment file.** Write `requirements_notebooks.txt` with pinned versions from the clean environment used in Phase 3.

**M5.5 Final audit.** Print `git log --oneline -n 20`, the tree of `notebooks/submission/`, `report_figures/`, and `artifacts/diagnostics/`, the unchanged lock hash, and a list of anything still stand-in or still open (for example, Hussain's conv-branch decision). Tag `notebooks-final-v1`. Do not push.

**GATE 5 (final):** show that audit and give me a 5-line message for Daniel and Hussain: which notebook each of them owns, how to run it in `FAST` mode, where the numbers come from, and the rule that nobody edits a number by hand.