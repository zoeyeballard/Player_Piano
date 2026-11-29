# Project Piano, Part 2a: Add an MLP, Compare It Fairly to the CNN, and Switch Only If the Evidence Says So

You are Cline, in the repo root for my COSC 3337 term project. **Part 1 and Part 2 Phases 0 to 8 are done** (`Project_Piano_1.md`, `Project_Piano_2.md`): the repo has the contract, a working stand-in or real code for each teammate's directory, my RBF/linear SVR search, the two-branch CNN with tuned learning rate and epoch, the out-of-fold (OOF) comparison, final-fit models, a notebook, and `ZOEY_PART_NOTES.md`.

The team now wants to try a **feedforward MLP** on the same data and **use it instead of the 1D CNN if it is more accurate and fits the data better.** This file adds the MLP **without deleting any CNN work**, compares the two under a rule written down **before** any MLP result exists, and then integrates whichever outcome the rule produces.

Execute the phases **in order**. Stop at every `GATE`, report in a few lines, and continue only after I say so.

## Why this is not just "train an MLP and see"

If we try a second model and keep whichever looks better, we pick the winner on noise about half the time, especially with ~3,000 simulated rows. So:
1. The decision rule is written and committed first (Phase 1).
2. Both neural models get a **matched tuning budget** (Phase 3).
3. The decision uses **CV on the 80% pool only**. The test set stays locked until the final evaluation.
4. The outcome is applied mechanically (Phase 4), and I confirm it at a gate.

## Global rules

1. **Do not touch the test set.** `piano.test_guard.load_test_once` must not be called anywhere in this file. `artifacts/TEST_USED.lock` must not exist at the end.
2. **Add, do not alter.** Existing CNN, SVR, data-access, and contract code stays as it is. Existing tests (`make test`) must pass before and after.
3. Edit only: `src/piano/zoey/` (new files and additive changes), `tests/zoey/`, `scripts/`, `notebooks/`, `artifacts/zoey/`, `CONTRACT.md`, `README.md`, `Makefile`, `ZOEY_PART_NOTES.md`, and (docs only, Phase 7) the two handoff `.md` files for Daniel and Hussain. Do **not** edit code in `src/piano/daniel/` or `src/piano/hussain/`.
4. No leakage: every fold fits its preprocessing on that fold's training rows only (use `fold_features`).
5. Everything seeded; `SEED = 42`; explicit CNN/MLP seeds. Same 5 seeds `(0,1,2,3,4)` for both neural models in the final comparison.
6. Commit after each milestone: `M2a.<phase>.<n>: <summary>`.
7. If a result looks wrong (MLP worse than the mean predictor, NaNs, a best value at a grid edge), stop and tell me.
8. Print timings. If a phase is projected to take more than about 20 minutes, reduce seeds or grid size and tell me what you cut.

---

## Phase 0: Snapshot and preflight

**M0.1 Safety net.** Confirm the tree is clean and the current branch (expected `zoey/models`). Tag the current state `pre-mlp-v1`. Create and switch to branch `zoey/mlp`. (Teammates branch from `zoey/models`; we merge back only after the Phase 4 gate.)

**M0.2 Are the existing results current?** Read `artifacts/zoey/selected_svr.json`, `selected_cnn.json`, `oof_comparison.csv`, and `artifacts/zoey/models/manifest.json`. Print: the split fingerprint, `piano.daniel.STAND_IN`, `piano.hussain.STAND_IN`, and the commit each artifact was generated from. If the current split fingerprint or either stand-in flag differs from what the artifacts recorded (for example a teammate's real code was swapped in after Phase 8), the CNN and SVR numbers are stale: run `make all` first so every comparison below is on the same data, and tell me.

**M0.3 Were the handoff docs already sent?** Check whether `src/piano/daniel/Project_Piano_Daniel.md` and `src/piano/hussain/Project_Piano_Hussain.md` exist (Phase 9 of Part 2 done) or `Project_Piano_Daniel.md` / `Project_Piano_Hussain.md` are still in the repo root (not yet placed). Report which. This decides how Phase 7 handles them.

**M0.4 Record the "before" numbers.** Write `artifacts/zoey/pre_mlp_snapshot.md` with: mean-predictor, linear SVR, RBF SVR, and CNN (clustered, natural, shuffled) CV RMSE/MAE/R² (mean and sd), the selected CNN config, the number of tuning configurations and training runs the CNN has had so far, and the mean absolute skill correlation from `diagnostics.skill_correlation_summary` (recompute it if not saved).

**GATE 0:** show the snapshot, the stale-or-current verdict, and where the handoff docs are.

---

## Phase 1: Pre-register the decision rule (before any MLP number exists)

**M1.1** Write `artifacts/zoey/decision_rule.md`, commit it, and print its commit hash. It must contain exactly this logic (fill in the numbers from the snapshot; do not change the logic after seeing MLP results):

**Data and protocol.** Same 80% pool, same 5 CV folds, same per-fold preprocessing, 5 seeds `(0,1,2,3,4)` per neural model, metrics from `piano.hussain.metrics`. Only CV results decide; the test set is not consulted.

**Fair-budget rule.** Each neural model gets a learning-rate sweep, an early-stopping-epoch selection, and the same (dropout x weight decay) sweep. The MLP additionally gets an architecture sweep (width and depth); the CNN's analogous structural tuning is whatever it already had (filters, kernel if Hussain's tuning has been done). The tuning budget (configurations and training runs) for each model is tabulated in the final report. If the MLP's budget is larger, say so.

**Quantities.** `d = mean CV RMSE(MLP) - mean CV RMSE(CNN)`, over all (seed, fold) entries; `s = max(sd_MLP, sd_CNN)` where sd is the seed-to-seed sd of the per-seed mean CV RMSE. `k = number of seeds (out of 5) for which the paired bootstrap 95% CI of RMSE(CNN seed i) minus RMSE(MLP seed i), computed on that seed's OOF predictions, excludes 0 in the MLP's favor` (symmetrically, `k'` in the CNN's favor).

**Decision.**
- **Path A (MLP becomes the team's neural model)** if either: (1) `d < -s` and `k >= 3`; or (2) `|d| <= s` (a statistical tie) **and** the CNN's ordering evidence is weak: the CNN with the clustered skill order is not better than the same CNN with shuffled skill orders by more than the seed-to-seed sd, **or** the mean absolute skill correlation is below 0.1. In a tie the MLP is preferred because it is simpler and makes no assumption about feature order.
- **Path B (CNN stays the team's neural model)** otherwise: that is, if `d > s` with `k' >= 3`, or if it is a tie but the clustered order clearly beats shuffled orders. The MLP is still reported as an additional comparison.
- **Mixed or unclear** (for example `d < -s` but `k < 3`): treat as a tie and apply the tie clause.

In **both** paths the MLP is included in the final fit and prediction interface, and the final test evaluation reports SVR, CNN, and MLP, with the *designated* neural model (per the decision) as the headline comparison against the SVR. The others are descriptive.

**Honesty clause.** Both results are reported whichever path wins; ties are called ties; the simulated-data caveat stays.

**GATE 1:** show me the rule and its commit hash. I will confirm with the team before you run anything else.

---

## Phase 2: Implement the MLP (additive)

**M2.1 `src/piano/zoey/mlp_net.py`.**
- `MLPConfig`: `lr=1e-3`, `weight_decay=1e-4`, `batch_size=64`, `epochs=100`, `hidden=(64, 32)`, `dropout=0.1`.
- `MLP(in_dim, hidden, dropout)`: `Linear -> ReLU -> Dropout` stacks, final `Linear(-> 1) -> Sigmoid`; `forward(x_all) -> (B,)` in (0, 1).
- `load_selected_mlp_config()`: reads `artifacts/zoey/selected_mlp.json`; returns defaults if it does not exist.
- Input is `FeatureSet.X_all` (standardized tabular features plus the ten skills). Build features with `fold_features(..., order_mode="natural")`. The MLP does not use the skill ordering at all, and must not call `compute_skill_order`.

**M2.2 Training.** In `src/piano/zoey/train.py` **add** `fit_mlp(cfg, train_fs, val_fs=None, seed=0, epochs=None, device=None)` mirroring `fit_cnn` (Adam, MSE, minibatches with a seeded generator, per-epoch train and val RMSE history) and `predict_mlp_model`. Do not modify `fit_cnn`.

**M2.3 `src/piano/zoey/mlp_tuning.py`.** Mirror the CNN tuning helpers, returning the same `CVResult` type:
- `cv_mlp(cfg, df, splits, seeds=(0,)) -> CVResult` (exactly `cfg.epochs` epochs per fold; OOF predictions aligned to `oof_row_ids`).
- `cv_mlp_curves(cfg, df, splits, max_epochs=150, seeds=(0,)) -> dict` with the same `{"val_rmse", "train_rmse"}` shapes, so the existing `best_epoch_from_curves` works unchanged.

**M2.4 Parameter counts.** Add `count_params(model)` and a helper returning the parameter count of the CNN (`PianoNet`) and the MLP for the report.

**M2.5 `tests/zoey/test_mlp.py`:** output shape and range; overfit a 64-row batch (train MSE drops by more than 50% in 300 steps); same seed on CPU gives the same result to 1e-6; OOF predictions from `cv_mlp` (tiny config) cover every pool row exactly once; no test row id appears in any MLP feature set; `compute_skill_order` is never called (monkeypatch it to raise).

**GATE 2:** report test results and both models' parameter counts.

---

## Phase 3: Matched tuning (CV only)

Use the same machinery for both models: 5 folds, 2 seeds per configuration in the sweeps, `max_epochs=150`, epoch chosen by `best_epoch_from_curves` (smoothed, 1-indexed). Apply the boundary rule everywhere: if a best value sits at the edge of its grid, extend one step (up to two extensions) and say if it still sits at an edge.

**M3.1 MLP sweep, in stages** (each stage fixes the winner of the previous one):
1. Learning rate in `{3e-4, 1e-3, 3e-3, 1e-2}` with the default architecture.
2. Architecture in `{(32,), (64,), (64, 32), (128, 64), (64, 64, 32)}` crossed with dropout in `{0.0, 0.1, 0.3}`.
3. Weight decay in `{0, 1e-4, 1e-3}`.
4. Re-pick the epoch from the curves for the final configuration.

**M3.2 Matched CNN sweep.** At the CNN's already-selected LR and conv/dense architecture, run the same (dropout x weight decay) sweep: set `dense_dropout = conv_dropout = d` for `d` in `{0.0, 0.1, 0.3}` and `weight_decay` in `{0, 1e-4, 1e-3}`, 2 seeds, re-pick the epoch for the best cell. If the best CNN cell beats the current selected CNN config, **update `selected_cnn.json`** (keep the old file as `selected_cnn_pre_mlp.json`) and record that.

**M3.3 Outputs** in `artifacts/zoey/`: `mlp_lr_cv_results.csv`, `mlp_arch_cv_results.csv`, `mlp_wd_cv_results.csv`, `cnn_matched_cv_results.csv`, `mlp_curves.png` (val RMSE curves, best epoch marked, mean-predictor RMSE as a horizontal line), `selected_mlp.json` (all hyperparameters, chosen epoch, seeds, split fingerprint, stand-in flags), and `tuning_budget.md`: a table with, for each of CNN and MLP, the number of configurations evaluated and total training runs (configs x folds x seeds), including the CNN work already done in Part 2 and any conv tuning found in `artifacts/hussain/`.

**GATE 3:** show the three MLP sweep tables, the selected MLP config, whether the CNN's config changed, and the budget table. Flag any best value at a grid edge. Do not continue until I say so.

---

## Phase 4: Head-to-head comparison and the decision

**M4.1 `src/piano/zoey/compare_neural.py`.** With the selected configs, produce OOF predictions over the 80% pool for, **5 seeds each**: CNN (clustered order), MLP. Reuse the saved results for the CNN natural-order and shuffled-order controls if the fingerprint and CNN config are unchanged; otherwise recompute them (5 shuffle seeds, 1 training seed each). Also include the mean predictor, linear SVR, and RBF SVR from `selected_svr.json`.

**M4.2 Metrics.** For each model: RMSE, MAE, R² per fold (mean and sd across folds) and, for the neural models, mean and sd across seeds. Add parameter count and mean training time per fit.

**M4.3 Bootstrap.** Paired `bootstrap_rmse_diff_ci` on OOF predictions, per seed: CNN vs MLP (report `k` and `k'` as defined in the rule), MLP vs RBF SVR, CNN vs RBF SVR. Report diff and 95% CI per seed and the counts.

**M4.4 Apply the rule mechanically.** Compute `d`, `s`, `k`, `k'`, the clustered-vs-shuffled comparison, and the skill-correlation figure; then write `artifacts/zoey/decision_outcome.md` stating **Path A or Path B**, the clause of the rule that applied, and all the numbers behind it. Do not interpret beyond the rule. Add a short "what this means" section of at most 6 lines that stays within what the numbers show (including whether either neural model meaningfully beats the SVR).

**M4.5 Outputs:** `artifacts/zoey/neural_comparison.csv` and `.md` (clean table plus bootstrap lines, banner listing stand-ins).

**GATE 4 (decision gate):** show the table, the bootstrap counts, and the outcome. I will confirm with the team before anything is integrated. If I say to override the rule, record the override and the reason in `decision_outcome.md` instead of hiding it.

---

## Phase 5: Integrate (only after Gate 4 confirmation)

Both paths do all of this; the difference is only the designation.

**M5.1 Final fit and prediction.** Extend `final_fit.py` so `fit_final` also trains the MLP for every seed with `selected_mlp.json` on the full 80% pool, saving `state_dict` and config per seed under `artifacts/zoey/models/`. Add `predict_mlp(models, df_rows) -> (n_seeds, n)` to `predict.py`. Add to `manifest.json`: `"designated_neural": "mlp"` (Path A) or `"cnn"` (Path B), the decision-rule commit hash, and the MLP config.

**M5.2 Contract.** Append to `CONTRACT.md` a "Zoey API, MLP additions" section with the signatures of `MLPConfig`, `load_selected_mlp_config`, `cv_mlp`, `cv_mlp_curves`, `predict_mlp`, and the new manifest key. Existing signatures are unchanged.

**M5.3 Tests.** `tests/zoey/test_predict.py` gains a save/load round-trip for MLP predictions (1e-6), the shape `(n_seeds, n)`, and the range check. Still no `load_test_once`.

**M5.4 Makefile.** Add `mlp_tune` and `neural_compare` targets and include them in `make all` in dependency order. `make all` must regenerate every artifact from scratch.

**GATE 5:** show the manifest, the round-trip results, and `make all` timing.

---

## Phase 6: Notebook and report notes

**M6.1 Notebook.** Extend `notebooks/zoey_model_tuning.ipynb`: an "MLP" section (architecture, tuning tables, curves), a "Neural model decision" section (decision rule text with its commit hash, the budget table, the comparison table, the bootstrap counts, the outcome). Keep `RERUN = False` default. Execute with `jupyter nbconvert --execute --to notebook --inplace` and confirm it runs without errors. No test-set cells.

**M6.2 `ZOEY_PART_NOTES.md`.** Update with numbers read from artifacts: the MLP method paragraph (inputs, layers, loss, regularization, tuning protocol), the selected config, and the comparison. Under **Caveats**, add: the decision rule was fixed before MLP results; matched-budget details; whether the MLP got a larger structural search; the CNN/MLP seed counts; simulated data; the test set still unused.

**M6.3 `PROPOSAL_DELTA.md`.** A short, report-ready deviation note: what the proposal said (1D CNN with correlation-ordered skills), what we tested (added an MLP), what the evidence showed, and what the final method is, in three short paragraphs plus one table of the key numbers. Write it so the team can paste it into the report and show it to the instructor. State plainly which path was taken and why.

**GATE 6:** show `PROPOSAL_DELTA.md` and the notebook run result.

---

## Phase 7: Update the teammate handoff docs (docs only) and merge

**M7.1 Update the handoff docs** according to where Phase 0 found them: edit `src/piano/daniel/Project_Piano_Daniel.md` and `src/piano/hussain/Project_Piano_Hussain.md` if they were placed, or the root copies if not. **Append** a section headed `## Update 2a (MLP added)` rather than rewriting. Do not touch anything else in those folders.

- **Both docs, both paths:** the new API is additive (`MLPConfig`, `load_selected_mlp_config`, `cv_mlp`, `cv_mlp_curves`, `predict_mlp`, `artifacts/zoey/selected_mlp.json`, manifest key `designated_neural`), no existing contract signature changed, the decision rule and outcome files to read, and the designated neural model.
- **Daniel's doc:**
  - Path A: the skill ordering and shuffled-order control remain deliverables, because they are the *evidence* for why the team moved from the CNN to the MLP (say that the control is now a supporting diagnostic, and that `run_shuffled_control` and the linear SVR analysis are unchanged).
  - Path B: nothing changes in his deliverables.
- **Hussain's doc:**
  - Path A: his convolutional branch becomes a comparison/ablation model; conv filter/kernel tuning is optional (do it only if there is time); the multi-seed result and the final evaluation now designate the **MLP** as the headline neural model, so `scripts/final_test_eval.py` must also evaluate `predict_mlp` per seed (mean and sd) and run the paired bootstrap per seed for SVR vs MLP; the CNN is reported as a secondary row.
  - Path B: his deliverables are unchanged, but `final_test_eval.py` additionally evaluates `predict_mlp` per seed as a secondary row.
  - Both paths: the freeze checklist gains "`selected_mlp.json` committed".

Show me the diff of each doc.

**M7.2 Verify nothing broke.** Run `pytest tests/contract -q`, `make test`, and `make all`. Confirm `artifacts/TEST_USED.lock` does not exist.

**M7.3 Merge and tag.** Merge `zoey/mlp` into `zoey/models` (fast-forward if possible). Tag `zoey-mlp-v1`. Print `git branch -vv`, `git log --oneline -n 15`, and the list of what is still a stand-in.

**GATE 7 (final):** show the audit and give me a 5-line message for Daniel and Hussain: what changed (additive MLP, designated neural model), which docs and artifacts to read, what each of them must do differently (if anything), and that they should `git pull` the updated `zoey/models` and re-run `make test` before continuing.