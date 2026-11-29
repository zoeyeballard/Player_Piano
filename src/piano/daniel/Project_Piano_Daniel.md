# Project Piano: Daniel's Handoff

**Your role: Data Pipeline and Model Interpretation.** This file gives you (1) full context for the repo and how your work plugs in, and (2) step-by-step instructions you can follow yourself or hand to an AI coding assistant. It lives in `src/piano/daniel/`, next to the code you will replace.

> **If you are an AI assistant reading this:** you are helping Daniel finish his part of a team ML project. Follow the steps in order. Edit only the files listed in "What you may edit." If this file and `CONTRACT.md` or the real code disagree, `CONTRACT.md` and the real code are the source of truth: tell Daniel about the discrepancy rather than guessing. Never train on, tune on, or evaluate against the held-out test rows. Ask before dropping any data rows. Stop at each CHECKPOINT and report briefly.

---

## 1. The project in one minute

Course: COSC 3337 Data Science I (UH). Three-person team. We predict `Automation_Probability_2030` (continuous, 0 to 1) for ~3,000 occupation records from the Kaggle dataset **"AI Impact on Jobs 2030"** (Khushi Yadav, `khushikyad001/ai-impact-on-jobs-2030`). The dataset is **simulated**, so our conclusions are about how well methods model this data, not forecasts for real jobs.

Two methods, same inputs, same partitions:
- **Support Vector Regression (SVR)**, the traditional method, on all 15 features.
- A **two-branch 1D CNN**, the neural network. A convolutional branch reads the 10 skill scores (ordered by correlation-based clustering so neighbors are related); a dense branch reads salary, experience, education, AI exposure, tech growth. The branches are combined for the final prediction.

Features (15): average salary, years of experience, education level, AI exposure index, tech growth factor, `Skill_1`..`Skill_10`. Job title is an identifier only. The **risk category column is never a feature** (it is derived from the target); it is used only to stratify splits.

Evaluation plan: a fixed 20% test set stratified by risk category; the same 5-fold CV splits on the remaining 80% for both methods; all preprocessing fit on training data only; the test set used once at the end. Metrics: RMSE (primary), MAE, R², a mean-predictor baseline, and a bootstrapped CI for the RMSE difference.

## 2. Who owns what

| Owner | Directory | Responsibilities |
|---|---|---|
| **Daniel (you)** | `src/piano/daniel/` | Load/clean data; stratified 80/20 split; 5-fold CV splits; preprocessing; correlation-based skill ordering; linear SVR coefficient analysis; shuffled-feature-order control experiment |
| Zoey | `src/piano/zoey/` | RBF SVR search; CNN dense branch and combining layers; tune learning rate and early-stopping epoch; CV comparison; final model fitting and prediction interface |
| Hussain | `src/piano/hussain/` | Evaluation code (RMSE, MAE, R², baseline, bootstrap CI); convolutional branch and its tuning; final test evaluation |

Zoey could not wait for your code, so **she built a working stand-in for your whole directory** (branch `daniel/stand-in`, tag `stand-in-v1`). Her code only talks to yours through the contract in section 4. Your job is to deliver the real version of `src/piano/daniel/` that satisfies that contract. When yours passes the contract tests, it replaces the stand-in with one command.

## 3. Repo facts (filled in at handoff)

```
Python:                 <<FILL: python version>>
Torch:                  <<FILL: torch version>>
Start from branch:      zoey/models          (create yours as: daniel/real)
Raw data file:          <<FILL: data/raw/<filename>.csv>>
Column names (config.COLS):
  job_title:            <<FILL>>
  salary:               <<FILL>>
  experience:           <<FILL>>
  education:            <<FILL>>   (levels seen: <<FILL: list>>)
  ai_exposure:          <<FILL>>
  tech_growth:          <<FILL>>
  skills:               <<FILL: Skill_1..Skill_10 exact names>>
  target:               <<FILL>>   (range verified: <<FILL>>)
  risk_category:        <<FILL>>   (values and counts: <<FILL>>)
Stand-in split:         seed=42, fingerprint=<<FILL: 12 hex chars>>, test rows=<<FILL>>, pool rows=<<FILL>>
Stand-in cleaning:      <<FILL: rows dropped/changed and rules, from artifacts/cleaning_report.md>>
Stand-in education enc: <<FILL: ordinal order or one-hot>>
Zoey's selected params: linear SVR=<<FILL: from artifacts/zoey/selected_svr.json best_linear>>;
                        CNN lr=<<FILL>>, epochs=<<FILL>> (artifacts/zoey/selected_cnn.json)
Contract tests:         pytest tests/contract/test_daniel_contract.py -q
Repo tests:             make test
```

## 4. The contract you must satisfy

Everything is referenced by a stable integer `row_id` (position in the raw CSV), never by a positional index.

```python
# src/piano/daniel/__init__.py
STAND_IN: bool                       # set to False in your version

# src/piano/daniel/data.py
def load_clean() -> pd.DataFrame
    """Cleaned data. All original columns plus int column 'row_id'. Keep the risk category and job title."""

@dataclass
class Fold: train_idx: np.ndarray; val_idx: np.ndarray        # arrays of row_ids
@dataclass
class Splits:
    test_idx: np.ndarray                                       # row_ids, ~20% of rows
    folds: list[Fold]                                          # 5 folds partitioning the remaining 80%
    seed: int
    fingerprint: str                                           # first 12 hex chars of sha256 over sorted ids
def make_splits(df, seed=SEED, test_size=0.2, n_folds=5) -> Splits   # stratified by risk category; writes artifacts/splits.json
def load_splits() -> Splits                                    # reads artifacts/splits.json
def rows(df, idx) -> pd.DataFrame                              # rows whose row_id is in idx, sorted by row_id

# src/piano/daniel/preprocess.py
@dataclass
class FeatureSet:
    X_tab: np.ndarray        # (n, k) standardized salary, experience, ai_exposure, tech_growth + encoded education
    X_skills: np.ndarray     # (n, 10) standardized skills, columns in skill_order
    X_all: np.ndarray        # (n, k+10) = concat(X_tab, X_skills)
    y: np.ndarray            # (n,) float32 target in [0, 1]
    tab_names: list[str]; skill_names: list[str]               # skill_names reflects the order used
class Preprocessor:
    def __init__(self, skill_order: list[str] | None = None): ...
    def fit(self, train_df) -> "Preprocessor"                  # scalers/encoders fit on train_df ONLY
    def transform(self, df) -> FeatureSet

# src/piano/daniel/skill_order.py
def compute_skill_order(train_df) -> list[str]                 # correlation-based clustering order; permutation of the 10 skills; deterministic; features only, never the target
def shuffled_skill_order(seed: int) -> list[str]               # seeded random permutation of the 10 skills

# src/piano/daniel/experiments.py
def linear_svr_coefficients(train_df) -> pd.DataFrame          # columns: feature, coefficient; sorted by |coefficient|
def run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED) -> pd.DataFrame
    """train_eval_fn(skill_order: list[str]) -> float (CV RMSE). Evaluates the clustered order and n_shuffles
    random orders; returns a DataFrame of order, score, plus a summary row (mean, std over shuffles)."""
```

**How the other code uses yours (do not break these assumptions):**
- Zoey builds CV data per fold with `Preprocessor(skill_order=compute_skill_order(fold_train_df)).fit(fold_train_df)`, so ordering and scaling are recomputed on each fold's training rows. They must work on any subset of rows, and `transform` must work on rows never seen in `fit`.
- `X_all` is what SVR reads; `X_tab` and `X_skills` are what the CNN branches read. Column order in `X_skills` must match `skill_names` exactly.
- Zoey's code reads the split from `artifacts/splits.json` through `load_splits()`.
- `run_shuffled_control` takes a callable on purpose: your module must **not** import anything from `piano.zoey` or `piano.hussain`.

## 5. What you may edit

- `src/piano/daniel/` (everything inside, except you should keep this file)
- `artifacts/splits.json` and `artifacts/daniel/` (your outputs)
- `tests/daniel/` (your own extra tests)
- `notebooks/daniel_pipeline_and_interpretation.ipynb`

Do **not** edit `src/piano/zoey/`, `src/piano/hussain/`, `CONTRACT.md`, or `tests/contract/` (if you think the contract is wrong, tell Zoey and Hussain; changing it affects all three of you).

## 6. Step-by-step guide

### Step 0: Orient (15 min)
1. Clone the repo and check out `zoey/models`. Create your branch: `git checkout -b daniel/real`.
2. Create a virtual environment and install `requirements.txt`.
3. Run `pytest tests/contract/test_daniel_contract.py -q`. They should pass against the stand-in. Read the test file; **it is your acceptance test**.
4. Read `CONTRACT.md`, `SWAP_GUIDE.md`, and the stand-in files in this directory. You may reuse any part of the stand-in, but understand it first and own the final version. Read `artifacts/cleaning_report.md` to see the decisions the stand-in made.

**CHECKPOINT 0:** tell the team the contract tests pass on your machine, and which Python version you use.

### Step 1: Data loading and cleaning (`data.py`)
1. `load_clean()` reads the raw CSV, adds `row_id` (position in the raw file), and applies your cleaning rules.
2. Inspect first: shape, dtypes, missing values, duplicates, categorical spellings, numeric ranges, and the target's range. The target must end up in [0, 1]. If it is stored as a percentage, rescale and document it.
3. Be conservative. **Never silently drop rows.** Write every rule with its row count to `artifacts/daniel/cleaning_report.md`. If a rule would affect more than 1% of rows, discuss it with the team first.
4. **Important for the team:** the number and identity of rows you keep determine the split. If your cleaning differs from the stand-in's, the partition will differ and Zoey's and Hussain's results must be regenerated. Compare your cleaning report with `artifacts/cleaning_report.md` and note every difference.

### Step 2: Splits (`data.py`)
1. `make_splits`: stratified 80/20 train/test split on the risk category (`train_test_split`, `stratify=`, seeded), then `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` on the 80% pool, again stratified by risk category.
2. Save `artifacts/splits.json` (row_ids, seed, fingerprint) and print the fingerprint.
3. **Partition decision (do this deliberately):** if you use the same cleaning and the same calls with `seed=42`, you may reproduce the stand-in's fingerprint exactly. If you do, tell the team: nothing downstream needs a new partition. If your fingerprint differs, yours becomes canonical; everyone re-runs. Either is fine, but the team must know which one happened. **Everyone must use the same `artifacts/splits.json`.**

### Step 3: Preprocessing (`preprocess.py`)
1. `StandardScaler` for numeric features, **fit on the training frame passed to `fit` only**. Test and validation rows are only transformed.
2. Encode education. If its levels have a natural order, use an ordinal encoding and document the order; otherwise one-hot. Either way `X_tab` stays numeric and `tab_names` lists every column.
3. `FeatureSet.y` is `float32` in [0, 1]. The risk category must never appear in any feature array.
4. `X_skills` columns must follow `skill_order` exactly (default: natural `Skill_1..Skill_10` if no order is given).

### Step 4: Skill ordering (`skill_order.py`)
1. Compute the correlation matrix of the 10 skills from the given frame (Spearman or Pearson; document your choice). Distance = `1 - |corr|`. Run average-linkage hierarchical clustering (`scipy.cluster.hierarchy`) and use the dendrogram leaf order (optionally with optimal leaf ordering). Same input must give the same order.
2. It must use **features only, never the target**. The contract test checks this by changing the target and confirming the order does not change.
3. `shuffled_skill_order(seed)` returns a seeded permutation (use `numpy.random.default_rng(seed)`).
4. Save a correlation heatmap to `artifacts/daniel/skill_corr.png` and write down the mean absolute off-diagonal correlation. **This number matters:** if the skills are nearly independent (mean absolute correlation below about 0.1), clustering has little real structure to find and the order is close to arbitrary. Say so plainly in your notes; that is a legitimate finding, not a bug.

### Step 5: Make the contract tests pass
Run `pytest tests/contract/test_daniel_contract.py -q` until everything is green. Then run the full pipeline twice and confirm the same split fingerprint. Set `STAND_IN = False` in `src/piano/daniel/__init__.py` and remove the stand-in banner comments from files you rewrote.

**CHECKPOINT 1:** tell Zoey: your branch name, your split fingerprint, and whether it matches the stand-in's.

### Step 6: Linear SVR coefficient analysis (`experiments.py`, plus notebook)
Goal from the proposal: see which features push an occupation toward higher automation risk.
1. `linear_svr_coefficients(train_df)`: fit `SVR(kernel="linear")` on standardized features from the **training pool** only (never test). Use Zoey's tuned linear parameters from `artifacts/zoey/selected_svr.json` (`best_linear`) if that file exists; otherwise use sensible defaults and say so. Return a DataFrame `feature, coefficient`, sorted by absolute value. Because features are standardized, coefficient magnitudes are comparable across features.
2. Make a horizontal bar chart (`artifacts/daniel/linear_svr_coefficients.png`) and a CSV.
3. Add a stability check: refit on each of the 5 training folds and show the coefficient range per feature, so readers can see which signs are stable.
4. Write 4 to 6 sentences of interpretation. Be careful about what it supports: a linear SVR coefficient describes this simulated dataset under a linear model. It is not a causal claim and not a statement about real occupations. Note any feature whose sign flips across folds.

### Step 7: Shuffled-feature-order control experiment
Goal from the proposal: test whether the convolution is actually exploiting the clustered order. `run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED)` takes a callable that trains the CNN under a given skill order and returns its CV RMSE. The training code is Zoey's; you only supply the experiment logic.

1. Implement `run_shuffled_control`: evaluate the clustered order (compute it on the training pool) and `n_shuffles` seeded random orders by calling `train_eval_fn(order)`. Return a DataFrame with each order, its score, and a summary row (mean and std over the shuffles).
2. Run it for real in your notebook once Zoey's `artifacts/zoey/selected_cnn.json` exists:

```python
from piano.zoey.data_access import load_all
from piano.zoey.piano_net import load_selected_cnn_config
from piano.zoey.cnn_tuning import cv_cnn
from piano.daniel.experiments import run_shuffled_control

df, splits = load_all()
cfg = load_selected_cnn_config()
fn = lambda order: cv_cnn(cfg, df, splits, seeds=(0, 1, 2), skill_order=order).mean_rmse
results = run_shuffled_control(fn, n_shuffles=5)
```
3. Report honestly. Compare the clustered score with the spread of the shuffled scores **and** with seed-to-seed noise (rerun the clustered order under several seeds). If the clustered order is within the shuffled range, the result is "no evidence the convolution exploits the ordering." That is a valid conclusion, and it is what you would expect if Step 4 showed weak skill correlations.

### Step 8: Notebook and write-up
1. `notebooks/daniel_pipeline_and_interpretation.ipynb`: data overview, cleaning summary, the split (with fingerprint and a stratification table showing risk-category proportions in train, test, and each fold), preprocessing, the skill correlation heatmap and ordering, the linear SVR coefficients with stability check, and the shuffled-control results. It must run top to bottom.
2. `artifacts/daniel/NOTES.md`: the facts the report needs (cleaning decisions, split method and fingerprint, encoding choices, skill ordering method and mean correlation, coefficient findings, control result), each with its number, plus caveats (simulated data, ordering is unsupervised, etc.).

### Step 9: Deliver and integrate
1. Commit on `daniel/real` and push. Message the team: branch name, fingerprint, and a one-paragraph summary of anything that differs from the stand-in.
2. **To swap into the integration branch** (Zoey does this, or you can): `scripts/swap_in_daniel.sh daniel/real`. It requires a clean tree, copies `src/piano/daniel` and `artifacts/splits.json` from your branch, runs the contract tests, and reports whether `STAND_IN` is now `False`. If a contract test fails, its name says which function differs.
3. Your analysis outputs (`artifacts/daniel/`, your notebook) come in with a normal `git merge daniel/real`; the directories are disjoint, so conflicts should not occur.
4. After the swap, Zoey runs `make all` to regenerate the SVR search, CNN tuning, and comparisons on your pipeline. Numbers will change; that is expected. Hussain's final test evaluation happens **only after** the swap and the re-run.

## 7. Pitfalls checklist

- [ ] Preprocessing fit on training rows only; never on the test rows, and never on all rows.
- [ ] Skill ordering uses features only; the contract test passes after changing the target.
- [ ] Risk category used for stratification only; it is not in any feature array.
- [ ] `row_id` is stable and unique; all indices in `splits.json` are `row_id`s.
- [ ] Same seed gives the same fingerprint on re-run.
- [ ] No rows silently dropped; every cleaning rule has a count in the report.
- [ ] Target in [0, 1] and `float32` in `FeatureSet.y`.
- [ ] `X_skills` column order matches `skill_names` and the requested `skill_order`.
- [ ] Your module imports nothing from `piano.zoey` or `piano.hussain`.
- [ ] The test rows are never used for the coefficient analysis, ordering, or anything else.
- [ ] `STAND_IN = False` set, and the stand-in banners removed from rewritten files.
- [ ] Notebook runs top to bottom, and `make test` passes after the swap.
- [ ] `artifacts/zoey/selected_mlp.json` is committed before the final test freeze.

## Update 2a (MLP added)

The preregistered rule selected **Path A: the MLP is the designated neural model**. Read `artifacts/zoey/decision_rule.md` (commit `ddee15e6b35843b34e8b71502679112e5f0a04e5`) and `artifacts/zoey/decision_outcome.md` for the rule and results. The comparison used the 80% training pool, five folds, and five seeds; the held-out test set remains unused. The current integration run used the updated Daniel implementation (`piano.daniel.STAND_IN=False`) and split fingerprint `ac599db668cc`.

The Zoey API is additive: `MLPConfig`, `load_selected_mlp_config`, `cv_mlp`, `cv_mlp_curves`, and `predict_mlp`; the selected configuration is in `artifacts/zoey/selected_mlp.json`, and `artifacts/zoey/models/manifest.json` records `designated_neural: "mlp"`. No existing contract signature changed. Your skill ordering and shuffled-order control remain deliverables: they are supporting diagnostics for why the CNN's ordering evidence did not justify keeping it as the designated neural model. The shuffled-order control is now a supporting diagnostic; `run_shuffled_control` and the linear-SVR analysis are unchanged.

Before the final test freeze, keep Daniel's implementation and split aligned with the team branch, and ensure `artifacts/zoey/selected_mlp.json` is committed. The MLP decision does not change your preprocessing, ordering, shuffled-control, or linear-SVR responsibilities.
