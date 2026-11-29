# Project Piano, Part 2: My Full Portion (RBF SVR Search + CNN Dense Branch, Combination, and Tuning)

You are Claude Code, in the repo root for my COSC 3337 term project. **Part 1 (`Project_Piano_1.md`) must already be done**: you should be on branch `zoey/models` (branched from `daniel/stand-in`), with `CONTRACT.md`, a working stand-in for Daniel's directory, and passing contract tests. Execute the phases below **in order**. Stop at every `GATE`, report in a few lines, and continue only after I say so (unless a gate says "continue automatically").

## What I own (from the team proposal)

**Model Tuning, Zoey Ballard**
- SVR: implement the RBF SVR and run the cross-validated search over C, epsilon, gamma, and kernel.
- CNN: build the dense branch (salary, experience, education, plus AI exposure and tech growth) and the layers that combine it with the convolutional branch; tune learning rate and early-stopping epoch with cross-validation.

**Two things I depend on that belong to teammates, so I build stand-ins for them (Phase 1):**
- Hussain: the convolutional branch (`src/piano/hussain/conv_branch.py`) and the evaluation code (`src/piano/hussain/metrics.py`).
- Daniel: already stood in during Part 1 (`src/piano/daniel/`).

The result: I can finish my entire portion alone, and every teammate piece can be swapped in later by replacing one directory.

## Global rules

1. **The test set is untouched in this whole file.** All tuning and comparison here uses cross-validation on the 80% pool only. The only code path to test rows is `piano.test_guard.load_test_once` (Phase 2), and nothing in Part 2 calls it.
2. **No leakage inside CV.** For every fold, the `Preprocessor` and the skill ordering are fit on that fold's training rows only.
3. Everything is seeded; `SEED = 42` from `config.py`. CNN seeds are explicit.
4. Edit only: `src/piano/zoey/`, `src/piano/hussain/` (stand-ins), `src/piano/test_guard.py`, `tests/`, `scripts/`, `notebooks/`, `artifacts/zoey/`, `CONTRACT.md`, `README.md`, `Makefile`. Do **not** modify `src/piano/daniel/`.
5. Mark every stand-in loudly (banner comment and `STAND_IN = True`).
6. Commit after each milestone: `M<phase>.<n>: <summary>`.
7. If a result looks surprising (a metric at the edge of the grid, validation RMSE worse than the mean predictor, NaNs), stop and tell me before polishing.
8. Use PyTorch unless the repo already uses something else. Use the best available device (CUDA, MPS, CPU) but keep everything deterministic on CPU for tests.
9. Print timings. If any single phase is projected to take more than about 20 minutes, reduce seeds or grid size and tell me.

---

## Phase 0: Preflight

**M0.1** Confirm branch is `zoey/models` and the tree is clean. Run `pytest tests/contract -q`; all must pass. Print: `piano.daniel.STAND_IN`, the split fingerprint, the row counts of train pool / test / each fold's val, the device, and the torch version.

**M0.2** Read `CONTRACT.md`, `README.md`, and `SWAP_GUIDE.md`. Summarize in five lines what the repo contains, so I can check you understood.

**GATE 0:** report the printed facts and your five-line summary.

---

## Phase 1: Stand-ins for Hussain, plus contract additions

**M1.1 Extend `CONTRACT.md`** with two new sections (copy exactly).

### Hussain contract

```python
# src/piano/hussain/__init__.py
STAND_IN: bool

# src/piano/hussain/metrics.py
def rmse(y_true, y_pred) -> float
def mae(y_true, y_pred) -> float
def r2(y_true, y_pred) -> float
def evaluate_all(y_true, y_pred) -> dict          # {"rmse": ..., "mae": ..., "r2": ...}
def mean_predictor_baseline(y_train, y_eval) -> dict
    """Predict mean(y_train) for every row of y_eval; return evaluate_all dict."""
def bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=2000, alpha=0.05, seed=SEED) -> dict
    """Paired bootstrap over rows. diff = RMSE(a) - RMSE(b). Returns {"diff","lo","hi"}."""

# src/piano/hussain/conv_branch.py
class ConvBranch(torch.nn.Module):
    out_dim: int
    def __init__(self, n_skills=10, n_filters=16, kernel_size=3, out_dim=32, dropout=0.1): ...
    def forward(self, x_skills):                  # (B, n_skills) -> (B, out_dim); input columns are in skill_order
        ...
```

Other files Hussain's code may write: `artifacts/hussain/selected_conv.json` with keys (all optional): `conv_n_filters`, `conv_kernel_size`, `conv_out_dim`, `conv_dropout`, `epochs`, `lr`. When present, these **override** the same-named fields in `artifacts/zoey/selected_cnn.json`.

### Zoey API (consumed by Daniel and Hussain)

```python
# src/piano/zoey/data_access.py
def load_all() -> tuple[pd.DataFrame, Splits]
def pool_df(df, splits) -> pd.DataFrame           # the 80% train+val pool; never contains test rows
@dataclass
class FoldData: train: FeatureSet; val: FeatureSet; skill_order: list[str]; train_ids: np.ndarray; val_ids: np.ndarray
def fold_features(df, splits, fold_i, order_mode="clustered", skill_order=None, shuffle_seed=0) -> FoldData
    # order_mode in {"clustered","natural","shuffled"}; an explicit skill_order list overrides order_mode.
    # Preprocessor and (for "clustered") the ordering are fit on that fold's TRAIN rows only.

# src/piano/zoey/piano_net.py
@dataclass
class CNNConfig:
    lr: float = 1e-3; weight_decay: float = 1e-4; batch_size: int = 64; epochs: int = 100
    dense_hidden: tuple = (64, 32); dense_dropout: float = 0.1; head_hidden: int = 32
    conv_n_filters: int = 16; conv_kernel_size: int = 3; conv_out_dim: int = 32; conv_dropout: float = 0.1
def load_selected_cnn_config() -> CNNConfig      # artifacts/zoey/selected_cnn.json, then overridden by artifacts/hussain/selected_conv.json

# src/piano/zoey/cnn_tuning.py
@dataclass
class CVResult:
    per_seed_fold_rmse: np.ndarray                # (n_seeds, n_folds)
    mean_rmse: float; sd_rmse: float              # over all (seed, fold) entries, ddof=1
    oof_pred: np.ndarray                          # (n_seeds, n_pool) aligned to oof_row_ids
    oof_row_ids: np.ndarray
def cv_cnn(cfg, df, splits, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> CVResult
    # trains each fold for exactly cfg.epochs epochs, predicts that fold's validation rows
def cv_curves(cfg, df, splits, max_epochs=150, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> dict
    # {"val_rmse": (n_seeds, n_folds, max_epochs), "train_rmse": same shape}
def best_epoch_from_curves(curves, smooth=5) -> tuple[int, float]    # (1-indexed best epoch, its smoothed mean val RMSE)

# src/piano/zoey/predict.py     (final models trained on the full 80% pool; no test rows used)
def load_final_models() -> "FinalModels"
def predict_svr(models, df_rows, kernel="rbf") -> np.ndarray          # (n,)
def predict_cnn(models, df_rows) -> np.ndarray                         # (n_seeds, n)

# src/piano/test_guard.py
def load_test_once(df, splits, confirm_final=False, force=False) -> pd.DataFrame
    # Returns the test rows. Raises TestSetLocked unless confirm_final=True.
    # Writes artifacts/TEST_USED.lock (timestamp, git commit, caller). Refuses a second call unless force=True.
```

Implement the Zoey API signatures as stubs now (raise `NotImplementedError`); later phases fill them in.

**M1.2 `src/piano/hussain/metrics.py`.** A real, careful implementation of the functions above with `numpy`. Inputs accept lists or arrays. `r2` uses `1 - SS_res/SS_tot` and may be negative. The bootstrap resamples row indices (paired) with `numpy.random.default_rng(seed)` and returns percentile CI.

**M1.3 `src/piano/hussain/conv_branch.py`.** `Conv1d(1, n_filters, kernel_size, padding="same")`, ReLU, **flatten (keep positional information)**, `Linear(n_filters * n_skills -> out_dim)`, ReLU, Dropout. Must work for kernel sizes 2, 3, 4, 5. Set `self.out_dim`. Banner comment: `# STAND-IN conv branch (written by Zoey). Replace with Hussain's; must pass tests/contract/test_hussain_contract.py`. `piano/hussain/__init__.py` sets `STAND_IN = True`.

**M1.4 `tests/contract/test_hussain_contract.py`:**
- `rmse/mae/r2` against hand-computed values on a small example; perfect prediction gives rmse 0 and r2 1; predicting the mean gives r2 of 0; a bad predictor gives negative r2.
- `mean_predictor_baseline` uses the **train** mean (use a case where train and eval means differ).
- `bootstrap_rmse_diff_ci`: deterministic for a fixed seed; identical predictors give `diff == 0` and `lo <= 0 <= hi`; `lo <= diff <= hi` for a clearly better model `b`; `diff` sign convention is RMSE(a) minus RMSE(b).
- `ConvBranch`: output shape `(B, out_dim)` for several `n_filters` and kernel sizes (2, 3, 4, 5), finite outputs, `out_dim` attribute set, gradients flow, and permuting input columns changes the output with fixed weights (not permutation invariant).

**M1.5 `scripts/swap_in_hussain.sh <git-ref>`:** same safety as `swap_in_daniel.sh`. Refuse on a dirty tree, run `git checkout <ref> -- src/piano/hussain artifacts/hussain`, run `pytest tests/contract/test_hussain_contract.py -q`, print whether `piano.hussain.STAND_IN` is now `False`, and remind me to re-run `make all`. Add a Hussain section to `SWAP_GUIDE.md`.

**GATE 1:** report passing contract tests and show the metrics on a toy example.

---

## Phase 2: Data access, leakage guards, and the test lock

**M2.1 `src/piano/zoey/data_access.py`.** Implement `load_all`, `pool_df`, `fold_features`, and `FoldData` per the contract:
- `pool_df`: rows whose `row_id` is in the union of all folds' train and val ids (the 80% pool).
- `fold_features`: build `df_train`/`df_val` from the fold's ids; `order = skill_order or (compute_skill_order(df_train) if "clustered" else shuffled_skill_order(shuffle_seed) if "shuffled" else the natural Skill_1..Skill_10 order)`; `Preprocessor(skill_order=order).fit(df_train)`; transform both. Cache results (keyed by fold, order tuple) so repeated sweeps are fast.

**M2.2 `src/piano/test_guard.py`.** `load_test_once` per the contract. Lock file at `artifacts/TEST_USED.lock` with JSON (UTC time, `git rev-parse HEAD`, caller). Define `TestSetLocked(Exception)`.

**M2.3 `tests/zoey/test_data_access.py`:**
- No test row id appears in `pool_df`, in any `FoldData`, or in any fold's train/val ids.
- For fold 0 and fold 1, `train` features have mean ~0 and std ~1 per numeric column while `val` features do not (fit-on-train-only).
- The clustered order may differ between folds; the shuffled order for a given seed is identical across folds; `natural` is `Skill_1..Skill_10`.
- `load_test_once(confirm_final=False)` raises `TestSetLocked`; a call with `confirm_final=True` in a **temporary artifacts directory** writes a lock, and a second call raises unless `force=True`. (Use `tmp_path` and monkeypatch the artifact dir so the real lock is never created.)
- Assert `artifacts/TEST_USED.lock` does **not** exist in the real repo after the tests run.

**GATE 2:** report test results and show that no test ids leak.

---

## Phase 3: RBF SVR cross-validated search (my SVR deliverable)

**M3.1 `src/piano/zoey/svr_search.py`.**
- `cv_svr(params, df, splits) -> dict`: for each of the 5 folds, get `fold_features` (clustered order, SVR ignores order but uses `X_all`), fit `sklearn.svm.SVR(**params)` on `train.X_all, train.y`, predict `val`. Return per-fold RMSE/MAE/R², their mean and sd, and out-of-fold predictions aligned to row ids.
- Always also compute the **mean-predictor baseline** per fold (train mean on val) using `piano.hussain.metrics`.
- Search, stage 1 (coarse): kernel in `{rbf, linear}`; `C` in `{0.1, 1, 10, 100}`; `epsilon` in `{0.01, 0.05, 0.1}`; for rbf only, `gamma` in `{"scale", 0.001, 0.01, 0.1}`.
- Stage 2 (refine): around the best rbf point, a finer log-spaced grid (about 3 to 5 values per parameter).
- **Boundary check:** if the best value of C, epsilon, or gamma sits at the edge of its grid, extend the grid one step in that direction and re-run, up to two extensions. Report if it still sits at an edge.

**M3.2 Outputs** in `artifacts/zoey/`:
- `svr_cv_results.csv`: every configuration with fold-mean and fold-sd of RMSE, MAE, R².
- `selected_svr.json`: `{"best_overall": {...}, "best_rbf": {...}, "best_linear": {...}, "mean_predictor": {...}, "split_fingerprint": ..., "daniel_stand_in": ..., "hussain_stand_in": ...}` with each entry holding the params plus `cv_rmse_mean`, `cv_rmse_sd`.
- `svr_heatmap.png`: mean val RMSE over C by gamma at the best epsilon (rbf).

**M3.3 Sanity checks to print:** best rbf versus best linear versus mean predictor (RMSE and R²). If best RBF RMSE is not at least a little better than the mean predictor (for example R² below 0.02), **stop and tell me**: it means the target is mostly noise relative to the features, which changes how we should frame the report.

**GATE 3:** show the three-way comparison, the selected parameters, and the boundary-check result. Do not continue until I say so.

---

## Phase 4: CNN architecture (my dense branch and combining layers)

**M4.1 `src/piano/zoey/piano_net.py`.**
- `CNNConfig` as in the contract and `load_selected_cnn_config()` (returns defaults if the JSON files do not exist yet; merge Hussain's overrides when present).
- `DenseBranch(in_dim, hidden=(64, 32), dropout)`: `Linear -> ReLU -> Dropout` stacks.
- `PianoNet(cfg, tab_dim, n_skills=10)`: `ConvBranch` (imported from `piano.hussain.conv_branch`, built from `cfg.conv_*`) on `x_skills`; `DenseBranch` on `x_tab`; concatenate; `Linear(-> head_hidden) -> ReLU -> Linear(-> 1) -> Sigmoid`. `forward(x_tab, x_skills) -> (B,)` in (0, 1).

**M4.2 `src/piano/zoey/train.py`.** `fit_cnn(cfg, train_fs, val_fs=None, seed=0, epochs=None, device=None)`: Adam with `cfg.lr` and `cfg.weight_decay`, MSE loss, minibatches of `cfg.batch_size` with a seeded `torch.Generator`, per-epoch history of train and val RMSE (val only if given), returns `(model, history)`. `predict(model, fs)` returns a NumPy array. Seed `torch`, `numpy`, `random`.

**M4.3 `src/piano/zoey/diagnostics.py`.** `skill_correlation_summary(df_train)`: mean absolute off-diagonal Pearson and Spearman correlation among the 10 skills, plus a heatmap saved to `artifacts/zoey/skill_corr.png`. Print the numbers. (Do not use Daniel's helper, so this still works after the swap.)

**M4.4 `tests/zoey/test_net.py`:**
- Output shape `(B,)` and values strictly in (0, 1).
- Overfit test: on 64 training rows, 300 steps drive train MSE down by more than 50%.
- Determinism: two runs with the same seed on CPU match final val RMSE to 1e-6; different seeds differ.
- The skill column order seen by the conv branch changes when `order_mode` changes (check `FoldData.skill_order` and `FeatureSet.skill_names`).

**GATE 4:** report test results, the skill correlation numbers, and an honest one-paragraph read: if the mean absolute skill correlation is below about 0.1, state clearly that clustering has little structure to exploit and the shuffled-order control will probably show little difference. Do not reframe or fix this; just report it.

---

## Phase 5: Cross-validated tuning of learning rate and early-stopping epoch

**M5.1 `src/piano/zoey/cnn_tuning.py`.** Implement `CVResult`, `cv_cnn`, `cv_curves`, `best_epoch_from_curves` exactly per the contract. `cv_curves` trains each (seed, fold) once for `max_epochs` and records per-epoch train and val RMSE; no early stopping inside the sweep. `best_epoch_from_curves` averages across seeds and folds, smooths with a moving average of width `smooth`, and returns the 1-indexed argmin and the smoothed value.

**M5.2 Learning-rate sweep.** `lr` in `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`, `max_epochs=150`, 2 seeds, all 5 folds, clustered order, default `CNNConfig` otherwise. For each LR: best epoch and best smoothed val RMSE. Choose the LR with the lowest best RMSE. Apply the same boundary rule as Phase 3 (extend the LR grid if the best sits at an edge).

**M5.3 Epoch selection.** At the chosen LR, report the best epoch and the range of epochs whose smoothed RMSE is within 0.5% of the best (a flat region means the exact epoch barely matters; say so). Final fixed epoch count = best epoch.

**M5.4 Outputs** in `artifacts/zoey/`: `cnn_lr_cv_results.csv`, `cnn_curves.png` (val RMSE curves per LR with the best epoch marked, plus the mean-predictor RMSE as a horizontal line), `selected_cnn.json` (`lr`, `epochs`, `weight_decay`, `batch_size`, dense settings, conv settings used, split fingerprint, stand-in flags, seeds used).

**M5.5 `tests/zoey/test_tuning.py`:** `best_epoch_from_curves` on a synthetic U-shaped curve returns the known minimum; shapes are right; `cv_cnn` with a tiny config (2 epochs, 1 seed) runs and returns OOF predictions covering every pool row exactly once.

**GATE 5:** show the LR table, the selected LR and epoch, the flat-region range, and the best CNN CV RMSE versus the best RBF SVR CV RMSE versus the mean predictor. Do not continue until I say so.

---

## Phase 6: Controls and the out-of-fold comparison (CV only, test untouched)

**M6.1 `src/piano/zoey/oof_compare.py`.** With the selected hyperparameters, produce out-of-fold (OOF) predictions over the 80% pool for:
1. mean predictor
2. linear SVR (`best_linear`)
3. RBF SVR (`best_rbf`)
4. CNN, clustered order (5 seeds)
5. CNN, natural order (5 seeds)
6. CNN, shuffled order (5 different shuffle seeds, 1 training seed each, same config)

For each: RMSE, MAE, R² via `piano.hussain.metrics.evaluate_all` computed per CV fold (mean and sd across folds), and for the CNN rows mean and sd across seeds. Also run `piano.daniel.experiments.run_shuffled_control` once as an **integration check** of Daniel's hook, with a `train_eval_fn` that wraps `cv_cnn(..., skill_order=order)`. Note in the output that this hook uses one fixed ordering for all folds, while row 4 recomputes the ordering per fold; a small difference between them is expected.

**M6.2 Bootstrap.** `bootstrap_rmse_diff_ci` on the OOF predictions: RBF SVR vs CNN-clustered (seed 0 predictions; state that), CNN-clustered vs CNN-shuffled (seed 0 vs shuffle seed 0), and RBF vs linear SVR. Report diff and 95% CI.

**M6.3 Outputs:** `artifacts/zoey/oof_comparison.csv` and `oof_comparison.md` (a clean table plus the bootstrap lines and a banner stating which pieces are stand-ins).

**M6.4 Plain-language read.** Print a 6 to 8 line summary: which method is best by CV RMSE, whether the CIs exclude zero, whether clustered beats shuffled (and by how much relative to seed-to-seed sd), and one sentence on what that implies for the convolution story. Report only what the numbers show.

**GATE 6:** show the table and the summary. This is the **minimum viable stopping point**: if I am short on time, Phases 0 to 6 plus Phase 7 are enough for my portion.

---

## Phase 7: Final fit and the prediction interface (still no test rows)

**M7.1 `src/piano/zoey/final_fit.py`.** `fit_final(seeds=(0,1,2,3,4))` on the **full 80% pool**: fit the `Preprocessor` and clustered skill order on the pool; fit the RBF SVR and linear SVR with the selected params; train the CNN for `cfg.epochs` epochs for each seed. Save under `artifacts/zoey/models/`: joblib for preprocessor, SVRs, and the skill order; `state_dict` per seed plus the exact config JSON; `manifest.json` (git commit, split fingerprint, selected params, `daniel.STAND_IN`, `hussain.STAND_IN`, timestamp).

**M7.2 `src/piano/zoey/predict.py`.** `FinalModels`, `load_final_models`, `predict_svr`, `predict_cnn` per the contract. `df_rows` is any slice of the cleaned dataframe (it has the raw columns, so the saved preprocessor transforms it). `predict_cnn` returns shape `(n_seeds, n)` with outputs in (0, 1).

**M7.3 `tests/zoey/test_predict.py`:** save-and-load round trip reproduces predictions to 1e-6; output shapes; predictions in range; running `predict_*` on pool rows gives training-set RMSE that is lower than or close to the CV RMSE (print both, flag if training RMSE is higher than CV RMSE). The tests must not call `load_test_once`.

**GATE 7:** show the manifest, the round-trip result, and the train-versus-CV RMSE comparison.

---

## Phase 8: One-command reproduction, notebook, and report notes

**M8.1 `Makefile`:** targets `test`, `svr`, `cnn_tune`, `oof`, `final_fit`, `notebook`, `all` (in dependency order). Each prints timings. `make all` must regenerate every artifact in `artifacts/zoey/` from scratch.

**M8.2 `notebooks/zoey_model_tuning.ipynb`** (generate with `nbformat`). Thin: it imports from `src/piano`, has a `RERUN = False` flag (load saved artifacts by default, recompute when `True`), and contains: a provenance cell printing `STAND_IN` flags and the split fingerprint; the skill correlation diagnostic; SVR search results (table and heatmap); the CNN architecture as a short text diagram; the LR curves and chosen epoch; the OOF comparison table and bootstrap lines; the final-fit manifest. No test-set cells. Execute it with `jupyter nbconvert --execute --to notebook --inplace` and confirm it runs top to bottom without errors.

**M8.3 `ZOEY_PART_NOTES.md`:** report-ready facts for my portion, numbers pulled **from the artifacts** (not retyped from memory): the methods I implemented in one paragraph each (RBF/linear SVR search, dense branch, combining layers, tuning protocol), the selected hyperparameters with CV mean and sd, the comparison table, and a **Caveats** list: simulated data; which pieces are stand-ins and must be re-run after swaps; ordering computed per fold in my CV versus once in the team plan; final epoch count was selected on 64%-size training folds and reused on the 80% pool; CNN uncertainty is across seeds and folds only.

**GATE 8:** show `make all` timing, the notebook run result, and the notes file.

---

## Phase 9: Handoff prompts for Daniel and Hussain

`Project_Piano_Daniel.md` and `Project_Piano_Hussain.md` should be in the repo root (I will have put them there). If either is missing, stop and ask me.

**M9.1 Reconcile with reality.** Each file has a block headed `## Repo facts` containing `<<FILL: ...>>` placeholders. Replace every placeholder with the real value from this repo (column names from `config.py`, split fingerprint, branch names, selected hyperparameters, Python and torch versions, exact test commands, artifact paths). Then check every function signature, path, and class name written in each file against the actual code and `CONTRACT.md`. **Where they disagree, `CONTRACT.md` and the real code win**: fix the handoff file, and tell me what you changed. Finally `grep -n "<<FILL" Project_Piano_*.md` must return nothing.

**M9.2 Place them in each owner's folder.** Move (with `git mv`) `Project_Piano_Daniel.md` to `src/piano/daniel/Project_Piano_Daniel.md` and `Project_Piano_Hussain.md` to `src/piano/hussain/Project_Piano_Hussain.md`. Update `README.md` to link both. Do **not** put any of my own artifacts in their folders.

**M9.3 Dry-run the integration claims.** In a throwaway worktree (`git worktree add /tmp/piano-swap-test zoey/models`), verify the swap story actually works: create a temporary branch, make a trivial edit inside `src/piano/daniel/` (for example a comment), commit it, run `scripts/swap_in_daniel.sh` against it, and confirm the contract tests pass and `make test` still passes. Do the same for `src/piano/hussain/`. Then remove the worktree and branches. Report anything that failed and fix it.

**M9.4 Final audit.** Print: `git branch -vv`, `git log --oneline -n 20`, the tree of `src/piano/` and `artifacts/`, confirmation that `artifacts/TEST_USED.lock` does **not** exist, and the list of everything that is still a stand-in. Tag `zoey-part2-v1`.

**GATE 9 (final):** show that audit, and give me a 5-line "what to send Daniel and Hussain" message listing which branch and file each of them should start from (they branch from `zoey/models`, name their branches `daniel/real` and `hussain/real`, and edit only their own directory plus `artifacts/<name>/`).