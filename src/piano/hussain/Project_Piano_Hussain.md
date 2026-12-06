# Project Piano: Hussain's Handoff

**Your role: Evaluation and final-model reporting.** This file gives you (1) full context for the repo and how your work plugs in, and (2) step-by-step instructions you can follow yourself or hand to an AI coding assistant. It lives in `src/piano/hussain/`.

> **If you are an AI assistant reading this:** you are helping Hussain finish his part of a team ML project. Follow the steps in order. Edit only the files listed in "What you may edit." If this file and `CONTRACT.md` or the real code disagree, `CONTRACT.md` and the real code are the source of truth: tell Hussain about the discrepancy rather than guessing. **Never touch the held-out test rows except through the single guarded final-evaluation step in Step 7.** Stop at each CHECKPOINT and report briefly.

---

## 1. The project in one minute

Course: COSC 3337 Data Science I (UH). Three-person team. We model `Automation_Probability_2030` (continuous, 0 to 1) for 3,000 occupation records from the Kaggle dataset **"AI Impact on Jobs 2030"** (Khushi Yadav, `khushikyad001/ai-impact-on-jobs-2030`). The dataset is **simulated**, so conclusions describe this data, not forecasts for real jobs.

**Current submission update:** the canonical submission notebooks use RBF/linear SVR and a feedforward MLP, with no CNN code or results. The historical CNN artifacts remain for provenance only. Daniel's implementation is real. Hussain's evaluation and analysis are real implementations; legacy `metrics.py` and `conv_branch.py` remain separately marked as stand-ins. The held-out test set was accessed in repeated troubleshooting runs while aligning CPU threading, so the current result is not a fresh one-shot evaluation.

Two methods, same inputs, same partitions:
- **Support Vector Regression (SVR)**, the traditional method, on all 15 features (RBF kernel tuned by cross-validation; a linear SVR for interpretation).
- A **two-branch 1D CNN**. A **convolutional branch** (yours) reads the 10 skill scores, ordered by correlation-based clustering so neighbors are related. A **dense branch** (Zoey's) reads salary, experience, education, AI exposure, tech growth. The two are concatenated and passed through combining layers (Zoey's) to a sigmoid output.

Evaluation plan: a fixed 20% test set stratified by risk category; the same 5-fold CV splits on the remaining 80%; preprocessing fit on training data only; frozen models scored on the held-out set. Metrics: RMSE, MAE, R², a mean-predictor baseline, and bootstrap intervals for the RMSE difference. Historical evaluation instructions below retain the original CNN context; it is not part of the current submission.

## 2. Who owns what

| Owner | Directory | Responsibilities |
|---|---|---|
| Daniel | `src/piano/daniel/` | Data loading/cleaning, splits, preprocessing, skill ordering, linear SVR coefficient analysis, shuffled-order control |
| Zoey | `src/piano/zoey/` | RBF/linear SVR search, MLP configuration and CV comparison, final model fitting, prediction interface |
| **Hussain (you)** | `src/piano/hussain/` | Evaluation code (RMSE, MAE, R², mean-predictor baseline, bootstrap CI), frozen-model evaluation, and residual analysis; legacy convolution code is outside the current submission |

Historically, Zoey wrote stand-ins for `metrics.py` and `conv_branch.py`. The current package marks Hussain's evaluation and analysis as real while retaining component-level stand-in flags for those legacy modules. The submission notebooks are self-contained and use their own verified metrics; the historical contract below is retained for team implementation context.

## 3. Repo facts (filled in at handoff)

```
Python:                 3.12.10 (Phase 3 clean notebook environment)
Torch:                  2.15.0+cpu (Phase 3 clean notebook environment)
Integration branch:     notebooks/final
Current split:          seed=42, fingerprint=ac599db668cc, test rows=600, pool rows=2400
Daniel's code:          STAND_IN=False
Hussain evaluation:     STAND_IN=False
Hussain analysis:       STAND_IN=False
Hussain metrics:        STAND_IN=True (legacy Zoey implementation)
Hussain ConvBranch:     STAND_IN=True (legacy CNN-only implementation)
Skill columns:          Skill_1 through Skill_10; target: Automation_Probability_2030; risk category: Risk_Category
Zoey's selected SVR:    best_rbf={C: 0.31622776601683794, epsilon: 0.0075, gamma: 0.0001};
                        CV RMSE=0.2473795608, fold SD=0.0019050594
Current MLP:            lr=0.0001, epochs=458, hidden=(64,64,32), dropout=0.7,
                        weight_decay=0.0001, batch_size=64; legacy selected CNN is not used
Mean-predictor CV RMSE: 0.2476159344  Verified FAST CV RMSE: SVR=0.2473795608, MLP=0.2476340367
Legacy CNN CV RMSE:     0.2476398433 (historical artifact only)
Stand-in conv design:   Legacy only: Conv1d(1,16,3,padding="same") -> ReLU -> Flatten ->
                        Linear(16*10 -> 32) -> ReLU -> Dropout(0.0); not in current submission
Contract tests:         pytest tests/contract/test_hussain_contract.py -q
Repo tests:             make test           Full regeneration: make all
Final models:           artifacts/zoey/models/   (manifest.json lists the commit and stand-in flags)
```

## 4. The contracts

### 4a. What you must provide

```python
# src/piano/hussain/__init__.py
STAND_IN: bool                       # False for Hussain's real evaluation/analysis
EVALUATION_STAND_IN: bool            # False
ANALYSIS_STAND_IN: bool              # False
METRICS_STAND_IN: bool               # True for the legacy module
CONV_BRANCH_STAND_IN: bool           # True for the legacy CNN-only module
LEGACY_STAND_IN: bool                # True when either legacy module is a stand-in

# src/piano/hussain/metrics.py
def rmse(y_true, y_pred) -> float
def mae(y_true, y_pred) -> float
def r2(y_true, y_pred) -> float                     # 1 - SS_res/SS_tot; may be negative
def evaluate_all(y_true, y_pred) -> dict            # {"rmse": ..., "mae": ..., "r2": ...}
def mean_predictor_baseline(y_train, y_eval) -> dict
    """Predict mean(y_train) for every row of y_eval; return the evaluate_all dict."""
def bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=2000, alpha=0.05, seed=SEED) -> dict
    """Paired bootstrap over rows. diff = RMSE(a) - RMSE(b). Returns {"diff", "lo", "hi"}."""

# src/piano/hussain/conv_branch.py
class ConvBranch(torch.nn.Module):
    out_dim: int
    def __init__(self, n_skills=10, n_filters=16, kernel_size=3, out_dim=32, dropout=0.1): ...
    def forward(self, x_skills):                    # (B, n_skills) -> (B, out_dim); columns are in skill_order
        ...
```

Optional output that **overrides** Zoey's selected values when present: `artifacts/hussain/selected_conv.json` with keys (all optional) `conv_n_filters`, `conv_kernel_size`, `conv_out_dim`, `conv_dropout`, `epochs`, `lr`.

The `ConvBranch` constructor must keep that signature (Zoey's `PianoNet` builds it from `CNNConfig` fields). Extra hyperparameters are fine if they have defaults. It must handle kernel sizes 2, 3, 4, 5, and it must **not be permutation invariant** in its input columns (the contract test checks this), since the whole point is that column order carries meaning.

### 4b. What you can use from Zoey's code

```python
# src/piano/zoey/data_access.py
def load_all() -> tuple[pd.DataFrame, Splits]
def pool_df(df, splits) -> pd.DataFrame            # the 80% pool; never contains test rows
def fold_features(df, splits, fold_i, order_mode="clustered", skill_order=None, shuffle_seed=0) -> FoldData

# src/piano/zoey/piano_net.py
@dataclass
class CNNConfig:
    lr: float = 1e-3; weight_decay: float = 1e-4; batch_size: int = 64; epochs: int = 100
    dense_hidden: tuple = (64, 32); dense_dropout: float = 0.1; head_hidden: int = 32
    conv_n_filters: int = 16; conv_kernel_size: int = 3; conv_out_dim: int = 32; conv_dropout: float = 0.1
def load_selected_cnn_config() -> CNNConfig        # Zoey's selected_cnn.json, then your selected_conv.json overrides

# src/piano/zoey/cnn_tuning.py
@dataclass
class CVResult:
    per_seed_fold_rmse: np.ndarray                  # (n_seeds, n_folds)
    mean_rmse: float; sd_rmse: float                # over all (seed, fold) entries, ddof=1
    oof_pred: np.ndarray                            # (n_seeds, n_pool), aligned to oof_row_ids
    oof_row_ids: np.ndarray
def cv_cnn(cfg, df, splits, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> CVResult
def cv_curves(cfg, df, splits, max_epochs=150, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> dict
    # {"val_rmse": (n_seeds, n_folds, max_epochs), "train_rmse": same shape}
def best_epoch_from_curves(curves, smooth=5) -> tuple[int, float]     # (1-indexed best epoch, smoothed mean val RMSE)

# src/piano/zoey/predict.py     (final models trained on the full 80% pool)
def load_final_models() -> "FinalModels"
def predict_svr(models, df_rows, kernel="rbf") -> np.ndarray            # (n,)
def predict_cnn(models, df_rows) -> np.ndarray                          # (n_seeds, n), values in (0, 1)

# src/piano/test_guard.py
def load_test_once(df, splits, confirm_final=False, force=False) -> pd.DataFrame
    # Returns the test rows. Raises TestSetLocked unless confirm_final=True.
    # Writes artifacts/TEST_USED.lock; refuses a second call unless force=True.
```

Zoey's CV code recomputes preprocessing and skill ordering on each fold's training rows, so nothing you do in tuning leaks validation data.

## 5. What you may edit

- `src/piano/hussain/` (everything inside; keep this file)
- `artifacts/hussain/` (your outputs, including `selected_conv.json`)
- `scripts/final_test_eval.py` (you create it)
- `tests/hussain/` (your own extra tests)
- `notebooks/hussain_evaluation_and_conv_tuning.ipynb`

Do **not** edit `src/piano/zoey/`, `src/piano/daniel/`, `CONTRACT.md`, `tests/contract/`, or `src/piano/test_guard.py`. If you think a contract or Zoey's API should change, tell the team first; changes affect all three of you.

## 6. Step-by-step guide

### Step 0: Orient (15 min)
1. Clone the repo and check out `zoey/models`; create your branch: `git checkout -b hussain/real`.
2. Create a virtual environment, install `requirements.txt`.
3. Run `pytest tests/contract/test_hussain_contract.py -q`; they pass against the stand-in. Read that test file: **it is your acceptance test**.
4. Read `CONTRACT.md`, `SWAP_GUIDE.md`, `artifacts/zoey/oof_comparison.md` (the current CV comparison and what is a stand-in), and the stand-in files in `src/piano/hussain/`. You can reuse them, but own what you ship.

**CHECKPOINT 0:** tell the team the contract tests pass on your machine and which Python version you use.

### Step 1: Evaluation metrics (`metrics.py`)
Implement the functions in 4a with `numpy`. Inputs may be lists or arrays; validate equal lengths and raise `ValueError` otherwise.
- `rmse`, `mae`, `r2` (`r2 = 1 - SS_res/SS_tot`; if `SS_tot == 0`, define behavior explicitly and document it).
- `mean_predictor_baseline(y_train, y_eval)` uses the **training** mean. This is the floor every model must beat; a model with `R² <= 0` is no better than that floor.
- `bootstrap_rmse_diff_ci`: paired bootstrap over row indices (`np.random.default_rng(seed)`), `n_boot` resamples, compute `RMSE(a) - RMSE(b)` on each resample, percentile CI at `alpha`. Sign: a **negative** diff means model `a` is better (lower RMSE).
- Write your own tests (`tests/hussain/test_metrics.py`): hand-computed values; perfect prediction gives RMSE 0 and R² 1; predicting the mean gives R² of 0; identical predictors give diff 0 with a CI containing 0; a clearly better `b` gives positive diff; determinism for a fixed seed.

### Step 2: Convolutional branch (`conv_branch.py`)
Design notes for the 1D convolution over the 10 **ordered** skill scores:
1. Input `(B, n_skills)`; unsqueeze to `(B, 1, n_skills)`; `Conv1d(1, n_filters, kernel_size, padding="same")`; ReLU. Optionally a second small convolution. Keep it small: ~3,000 rows overfit easily, and the shared filter weights are the reason to use a convolution at all.
2. Aggregate to `(B, out_dim)`. Flatten followed by a linear layer keeps positional information. Global pooling is allowed, but it discards position, so a shuffled-order control would then only test local-window combinations. State whichever you choose and why in your notes.
3. Dropout at the end. Set `self.out_dim`. Support kernel sizes 2, 3, 4, 5.
4. The evaluation and analysis implementations are real (`STAND_IN = False`). Keep the component flags and stand-in banners on the legacy `metrics.py` and `conv_branch.py` accurate; the current submission does not use CNN.
5. Run `pytest tests/contract/test_hussain_contract.py -q` until green, then `make test`.

**CHECKPOINT 1:** tell the team the contract passes with your real code and describe the architecture in 3 lines.

### Step 3: Tune filter count and kernel size
Use Zoey's CV helpers; do not write your own training loop.

```python
import dataclasses
from piano.zoey.data_access import load_all
from piano.zoey.piano_net import load_selected_cnn_config
from piano.zoey.cnn_tuning import cv_curves, cv_cnn, best_epoch_from_curves

df, splits = load_all()
base = load_selected_cnn_config()
rows = []
for F in (8, 16, 32):
    for k in (2, 3, 5):
        cfg = dataclasses.replace(base, conv_n_filters=F, conv_kernel_size=k)
        curves = cv_curves(cfg, df, splits, max_epochs=150, seeds=(0, 1))
        epoch, _ = best_epoch_from_curves(curves)
        cfg = dataclasses.replace(cfg, epochs=epoch)
        res = cv_cnn(cfg, df, splits, seeds=(0, 1, 2))
        rows.append(dict(F=F, k=k, epoch=epoch, rmse=res.mean_rmse, sd=res.sd_rmse))
```

Protocol:
1. Re-pick the early-stopping epoch **for every configuration** (the best epoch shifts with model size).
2. Choose the configuration with the lowest mean CV RMSE. If several are within one `sd` of the best, prefer the smaller model, and say that you did.
3. Boundary check: if the best filter count or kernel size is at an edge of the grid, extend one step.
4. Optionally check `conv_out_dim` in `{16, 32, 64}` and `conv_dropout` in `{0.0, 0.1, 0.3}` at the chosen filters/kernel, and learning rates one step either side of Zoey's chosen `lr`.
5. Save a CSV of all configurations and a plot to `artifacts/hussain/`, and write `artifacts/hussain/selected_conv.json` (keys listed in 4a). It overrides Zoey's values, so include `epochs` and `lr` only if you re-tuned them.
6. **Multi-seed run (your deliverable):** with the selected config, run CV with at least 5 seeds (`cv_cnn(cfg, df, splits, seeds=(0,1,2,3,4))`) and report mean and standard deviation of CV RMSE, MAE, and R² across seeds (compute MAE and R² from `oof_pred` with your metrics).

**CHECKPOINT 2:** share the configuration table, the chosen config, and the 5-seed mean and sd, next to the mean-predictor baseline and the best SVR CV RMSE. Be honest if the CNN does not beat the SVR; that is a result, not a failure.

### Step 4: Residual and error tooling (`src/piano/hussain/analysis.py`, your own helper module)
Write helpers you will use in Step 6 and in the notebook:
- `residual_table(y_true, y_pred, df_rows)`: residual = `y_true - y_pred`, with the risk category and the features attached.
- Plots: residuals versus predicted, residual histogram, and a normal QQ plot.
- Error by group: residual mean and sd per risk category; RMSE within the top quartile of true `y` (the high-risk end that RMSE penalizes most).
- Systematic error: bin each continuous feature into quartiles and report mean residual per bin; flag any bin where the mean absolute residual is more than about 1.5 times the overall MAE.
- Heteroscedasticity check: correlation between `|residual|` and the prediction, or residual sd across prediction quintiles.
- Worst 10 predictions (by absolute residual) with job title; remind readers the data is simulated.

Rehearse all of this on **CV out-of-fold predictions** (`CVResult.oof_pred` with `oof_row_ids`), not on test rows.

### Step 5: Final evaluation script, written and rehearsed (`scripts/final_test_eval.py`)
The script does, in this order:
1. `df, splits = load_all()`; `models = load_final_models()`.
2. `test_df = load_test_once(df, splits, confirm_final=True)`. This is the **only** line allowed to touch the test rows. It writes `artifacts/TEST_USED.lock` and refuses to run a second time. Require a command-line flag `--confirm-final`; without it, exit with a message.
3. Metrics with `evaluate_all` for: the mean-predictor baseline (**training pool** mean; `y_train = pool_df(df, splits)[target]`), the RBF SVR (`predict_svr`), the linear SVR (`predict_svr(..., kernel="linear")`), and the CNN per seed (`predict_cnn` returns `(n_seeds, n)`; report mean and sd across seeds).
4. Bootstrap: for each CNN seed, `bootstrap_rmse_diff_ci(y_test, svr_pred, cnn_pred[seed])`. **Primary reporting rule:** show the diff and CI for every seed and state in how many seeds the CI excludes 0. Do not average the CNN seeds into one ensemble prediction for this test; that would give the CNN an advantage the SVR does not get.
5. SVR residual analysis on the test set using Step 4's helpers (this is explicitly in your assignment).
6. Write `artifacts/hussain/final_test_results.csv`, `final_test_results.md` (a clean table, a banner listing which components were stand-ins, the split fingerprint, the git commit), and residual figures.

Add a `--rehearsal` mode that runs **the same code** on a random 20% subset of **pool** rows, using the final models, without calling `load_test_once`. Print a bold banner: `REHEARSAL ON TRAINING DATA: PLUMBING TEST ONLY, NUMBERS ARE OPTIMISTIC`. Run the rehearsal until the whole script works. **Do not run the real mode yet.**

### Step 6: Notebook
`notebooks/hussain_evaluation_and_conv_tuning.ipynb`: the architecture and design choices, the filter/kernel tuning table and plot, the 5-seed result, the residual analysis rehearsed on OOF predictions, and (after Step 7) the final test table. It must run top to bottom. Do not put a cell that calls `load_test_once` directly; load the saved `final_test_results.csv` instead.

### Step 7: Final test evaluation (only when the freeze checklist is complete)

**Freeze checklist. All must be true before running the real mode:**
- [x] `piano.daniel.STAND_IN` and Hussain's evaluation/analysis `STAND_IN` are `False`; legacy metrics and conv component flags remain explicit.
- [ ] All three of you use the same `artifacts/splits.json` (compare fingerprints in chat).
- [ ] Zoey re-ran `make all` **after** the implementation swap; generated provenance records the real evaluation/analysis status and the legacy metrics/conv status separately.
- [ ] `selected_svr.json`, `selected_cnn.json`, `selected_mlp.json`, and your `selected_conv.json` are committed. **No further tuning after this point.**
- [ ] `make test` passes and `artifacts/TEST_USED.lock` does not exist.
- [ ] The team agreed in chat that today is the day. (The test set can be used once; a second look at it turns it into tuning data.)

Then run: `python scripts/final_test_eval.py --confirm-final`. Commit the lock file and the results. If anything goes wrong mid-run, do not rerun with `force=True` without telling the team why; write down what happened.

### Step 8: Deliver and integrate
1. Commit on `hussain/real` and push. Message the team: branch name, the selected conv config, and the 5-seed CV result.
2. **To swap into the integration branch** (Zoey does this, or you can): `scripts/swap_in_hussain.sh hussain/real`. It requires a clean tree, copies `src/piano/hussain` and `artifacts/hussain` from your branch, runs your contract tests, and reports whether `STAND_IN` is now `False`. Failing test names say which contract item differs.
3. Your analysis helpers, notebook, and `scripts/final_test_eval.py` come in with a normal `git merge hussain/real` (the directories are disjoint).
4. After the swap, Zoey runs `make all`, because her tuned SVR/CNN comparison and final models use your metrics and your conv branch. Numbers will change; that is expected. Step 7 happens after that.

## 7. Pitfalls checklist

- [ ] The test rows are touched in exactly one place (`load_test_once` in the final script), exactly once.
- [ ] `mean_predictor_baseline` uses the training mean, not the evaluation mean.
- [ ] Bootstrap is paired (same resampled rows for both models) and the sign convention is `RMSE(a) - RMSE(b)`.
- [ ] CNN results reported as mean and sd over at least 5 seeds; no seed-averaged ensemble in the model comparison.
- [ ] Epoch re-picked for every conv configuration; the grid extended if the best sits at an edge.
- [ ] `ConvBranch` keeps the constructor signature and supports kernel sizes 2 to 5; output shape is `(B, out_dim)`.
- [ ] `ConvBranch` is not permutation invariant in its input columns.
- [ ] Your `src/piano/hussain/` imports nothing from `piano.zoey` or `piano.daniel`.
- [x] Hussain evaluation and analysis are marked real; legacy metrics and conv-branch banners remain because those modules are still stand-ins.
- [ ] The final results file names which components were stand-ins and carries the split fingerprint and commit.
- [ ] Claims in the write-up stay inside what the simulated data supports.
- [ ] `artifacts/zoey/selected_mlp.json` is committed before the final test freeze.

## Update 2a (MLP added)

The preregistered rule selected **Path A: the MLP is the designated neural model**. Read `artifacts/zoey/decision_rule.md` (commit `ddee15e6b35843b34e8b71502679112e5f0a04e5`) and `artifacts/zoey/decision_outcome.md` for the rule and results. The comparison used the 80% training pool, five folds, and five seeds; the held-out test set remains unused. The frozen artifacts preserve their original `hussain_stand_in=True` provenance for the legacy metrics and conv components; the current package separately marks Hussain's evaluation and analysis implementations as real.

The additive Zoey API is `MLPConfig`, `load_selected_mlp_config`, `cv_mlp`, `cv_mlp_curves`, and `predict_mlp`; its selected configuration is in `artifacts/zoey/selected_mlp.json`, and `artifacts/zoey/models/manifest.json` records `designated_neural: "mlp"`. Existing CNN APIs and contract signatures are unchanged. Your convolutional branch is now a comparison/ablation model; conv filter/kernel tuning is optional if time permits.

Hussain's evaluation work is integrated, including `scripts/final_test_eval.py`, residual analysis, and MLP reporting helpers. Keep its final-evaluation mode guarded and do not unlock the test set again. Current submission notebooks are standalone and no-CNN; the legacy package flags preserve the provenance of the still-stand-in metrics and CNN branch.

Before the final test freeze, commit `artifacts/zoey/selected_mlp.json` along with the other selected configurations. The final evaluation must also retain the stand-in banner, split fingerprint, and commit provenance.
