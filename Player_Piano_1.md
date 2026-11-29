# Project Piano, Part 1: Scaffold, Kaggle Import, and a Swappable Stand-In for Daniel's Work

You are Claude Code, working in the repo root for my COSC 3337 term project. Execute the phases below **in order**. Stop at every `GATE` and report in a few lines before continuing. Do not skip ahead.

## Context

- Goal: predict `Automation_Probability_2030` (continuous, 0 to 1) for ~3,000 occupation records using **RBF/linear SVR** (traditional method) and a **two-branch 1D CNN** (neural network). Both use the same data partitions.
- Dataset: Kaggle, "AI Impact on Jobs 2030" by Khushi Yadav, `khushikyad001/ai-impact-on-jobs-2030`. About 3,000 rows and 18 columns: job title, average salary, years of experience, education level, AI exposure index, tech growth factor, `Skill_1`..`Skill_10`, the target, and a risk category column. The dataset is simulated, so conclusions are about how well the methods model this data, not about real occupations.
- Features: 15 inputs (salary, experience, education, AI exposure, tech growth, 10 skills). Job title is an identifier only. The risk category column is **never a feature** (it is derived from the target) but **is** used to stratify splits.
- Team ownership, one directory per owner so work can be swapped without merge pain:

| Owner | Directory | Responsibilities |
|---|---|---|
| Daniel | `src/piano/daniel/` | Load/clean data, stratified 80/20 split, 5-fold CV splits, preprocessing, correlation-based skill ordering, linear SVR coefficient analysis, shuffled-order control experiment |
| Zoey (me) | `src/piano/zoey/` | RBF SVR search, CNN dense branch + combining layers, tune learning rate and early-stopping epoch (Part 2) |
| Hussain | `src/piano/hussain/` | Evaluation code (RMSE, MAE, R², mean-predictor baseline, bootstrap CI), convolutional branch, final SVR/CNN test evaluation |

- **Problem:** I do not have Daniel's code. This file builds a **real, working stand-in** for his part on its own git branch, behind a fixed contract, so my code never depends on how his is written. When his real code arrives, it replaces one directory and must pass the same contract tests.

## Global rules

1. Inspect before assuming. Never invent column names or data facts; print what is actually in the CSV.
2. The held-out test set is sacred. In Part 1 nothing may train on, tune on, or report metrics from test rows.
3. All randomness is seeded (`SEED = 42` in config). Same seed, same outputs.
4. Edit only the files named in each milestone. Commit after every milestone with message `M<phase>.<n>: <summary>`.
5. If something is ambiguous (column mapping, education ordering, odd values), stop and ask me. Do not guess silently.
6. Keep code readable with docstrings on public functions. Prefer standard `numpy`, `pandas`, `scikit-learn`, `scipy`.

---

## Phase 0: Environment and repo

**M0.1 Repo state.** Check whether this is a git repo and report `git status` and the current branch. If it is not a repo, `git init` and make the default branch `main`. If it already has commits, do not rewrite history; work from the current branch and tell me its name.

**M0.2 Python environment.** Create `.venv` (Python 3.10+), and write `requirements.txt` with: `numpy pandas scikit-learn scipy matplotlib seaborn torch kagglehub jupyter nbformat nbconvert pytest`. Install them. Detect the best torch device (CUDA, then MPS, then CPU) and print it. Add `.venv/`, `__pycache__/`, `.ipynb_checkpoints/` to `.gitignore`.

**M0.3 Layout.** Create exactly this structure (empty `__init__.py` where needed):

```
src/piano/__init__.py
src/piano/config.py
src/piano/daniel/__init__.py
src/piano/zoey/__init__.py
src/piano/hussain/__init__.py
tests/contract/
scripts/
data/raw/  data/processed/
artifacts/
notebooks/
CONTRACT.md
README.md
```

Make the package importable (`pip install -e .` with a minimal `pyproject.toml`, or a `conftest.py` that adds `src` to the path). Verify `python -c "import piano"` works.

**GATE 0:** report branch name, device, and the tree.

---

## Phase 1: Import the Kaggle dataset

**M1.1 Download.** Use `kagglehub.dataset_download("khushikyad001/ai-impact-on-jobs-2030")`. Copy the CSV into `data/raw/` keeping its original filename. If the download fails (auth, network), tell me exactly what to do manually (download from the dataset page, drop the CSV into `data/raw/`) and wait.

**M1.2 Inspect.** Print shape, column names with dtypes, `head()`, missing values per column, duplicate row count, unique values of every categorical column, and min/max/mean of every numeric column. Expect roughly (3000, 18); report any mismatch.

**M1.3 Column map.** Write `src/piano/config.py` with real column names found in the file:

```python
SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
RAW_DIR, PROCESSED_DIR, ARTIFACT_DIR = ...   # pathlib paths
COLS = dict(
    job_title=..., salary=..., experience=..., education=...,
    ai_exposure=..., tech_growth=...,
    skills=[...10 names, in order Skill_1..Skill_10...],
    target=..., risk_category=...,
)
TAB_FEATURES = [salary, experience, education, ai_exposure, tech_growth]  # dense-branch inputs
```

Also verify and report: the target's range (is it 0 to 1, or 0 to 100?), the risk category's distinct values and counts, and the education level values. If the target is not in [0, 1], stop and ask me before rescaling.

**GATE 1:** show me the column mapping, the target range, the risk-category counts, and the education values. Wait for my OK on the mapping before Phase 2.

---

## Phase 2: Contract and contract tests (on `main`)

Write `CONTRACT.md` and matching stubs so any implementation of Daniel's directory (stand-in or real) can be validated.

### The contract (copy this into `CONTRACT.md`)

All row references use a stable integer `row_id` (position in the raw CSV), never a positional index.

```python
# src/piano/daniel/data.py
def load_clean() -> pd.DataFrame
    """Cleaned data. Includes all original columns plus int column 'row_id'."""

@dataclass
class Fold: train_idx: np.ndarray; val_idx: np.ndarray      # row_ids
@dataclass
class Splits:
    test_idx: np.ndarray                                     # row_ids, ~20%
    folds: list[Fold]                                        # 5 folds over the remaining 80%
    seed: int
    fingerprint: str                                         # first 12 hex chars of sha256 over sorted ids
def make_splits(df, seed=SEED, test_size=0.2, n_folds=5) -> Splits   # stratified by risk category; writes artifacts/splits.json
def load_splits() -> Splits                                  # reads artifacts/splits.json
def rows(df, idx) -> pd.DataFrame                            # df rows whose row_id is in idx, sorted by row_id

# src/piano/daniel/preprocess.py
@dataclass
class FeatureSet:
    X_tab: np.ndarray        # (n, k) standardized TAB_FEATURES, education encoded
    X_skills: np.ndarray     # (n, 10) standardized skills, columns in skill_order
    X_all: np.ndarray        # (n, k+10) = concat(X_tab, X_skills), for SVR
    y: np.ndarray            # (n,) float32 target in [0, 1]
    tab_names: list[str]; skill_names: list[str]             # skill_names reflects the order used
class Preprocessor:
    def __init__(self, skill_order: list[str] | None = None): ...
    def fit(self, train_df) -> "Preprocessor"                # scalers/encoders fit on train_df ONLY
    def transform(self, df) -> FeatureSet

# src/piano/daniel/skill_order.py
def compute_skill_order(train_df) -> list[str]               # correlation-based clustering order; a permutation of the 10 skills; deterministic; uses features only, never the target
def shuffled_skill_order(seed: int) -> list[str]             # seeded random permutation of the 10 skills

# src/piano/daniel/experiments.py
def linear_svr_coefficients(train_df) -> pd.DataFrame        # feature, coefficient, sorted by |coef|
def run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED) -> pd.DataFrame
    """train_eval_fn(skill_order: list[str]) -> float (CV RMSE). Returns clustered vs shuffled results."""

# src/piano/daniel/__init__.py
STAND_IN: bool                                               # True for my stand-in, False for Daniel's real code
```

**M2.1** Write `CONTRACT.md` as above, plus a short "how to swap in the real code" note (finished in Phase 4).

**M2.2** Create the module files with stubs raising `NotImplementedError`, signatures exactly as above, and `STAND_IN = True` in `daniel/__init__.py` for now.

**M2.3** Write `tests/contract/test_daniel_contract.py`. It must test whatever implementation is currently in `src/piano/daniel/`:

- `load_clean()` has `row_id`, unique and stable across two calls; target in [0, 1]; no nulls in features or target.
- Splits: test is 20% (±1 row); test, and every fold's train/val, have no overlap; each row of the 80% pool appears in exactly one `val_idx`; `make_splits` is deterministic (same fingerprint twice); risk-category proportions in test and in each fold's val are within 3 percentage points of the full data; `load_splits()` round-trips what `make_splits` wrote.
- Preprocessing: after `fit(train_df)`, numeric columns in `X_tab`/`X_skills` of the training rows have mean about 0 and std about 1, while test rows do not (proves fit on train only); shapes are consistent; `X_all` equals the concat; `y` is float32 in [0, 1]; the risk category column is not in any feature array.
- Skill order: a permutation of the 10 skills; deterministic; unchanged if target values are altered (proves features only); `Preprocessor(skill_order=...)` returns `X_skills` columns in exactly that order; `shuffled_skill_order(seed)` is deterministic and differs across seeds.
- `linear_svr_coefficients` returns 15 rows; `run_shuffled_control` calls `train_eval_fn` with valid permutations.

On `main` these tests are expected to fail (stubs). Confirm they fail for the right reason (`NotImplementedError`), then commit.

**GATE 2:** show me the test list and the expected-failure output.

---

## Phase 3: Stand-in for Daniel's work (branch `daniel/stand-in`)

`git checkout -b daniel/stand-in` from `main`. Implement **everything in the contract** in `src/piano/daniel/` as a genuine, careful implementation (not a mock). Touch nothing outside `src/piano/daniel/`, `artifacts/`, `data/processed/`.

**M3.1 Loading and cleaning (`data.py`).** Read the raw CSV, add `row_id`. Handle missing values, duplicates, and odd categorical spellings **conservatively**: do not drop rows silently. Write every decision, with counts, to `artifacts/cleaning_report.md`. If any rule would drop more than 1% of rows, stop and ask me.

**M3.2 Splits (`data.py`).** `make_splits`: `train_test_split` stratified by risk category (seeded), then `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` on the 80% pool, again by risk category. Warn if any risk category has fewer than 10 rows. Save `artifacts/splits.json` (row_ids, seed, fingerprint) and print the fingerprint.

**M3.3 Preprocessing (`preprocess.py`).** `StandardScaler` for numeric features, fit on the given training frame only. Education: use ordinal encoding if the levels have a natural order (document the order used in the cleaning report), otherwise one-hot. Never use the risk category column as a feature.

**M3.4 Skill ordering (`skill_order.py`).** Compute the Spearman or Pearson correlation matrix of the 10 skills from the given frame, distance = `1 - |corr|`, average-linkage hierarchical clustering (`scipy.cluster.hierarchy`), use the dendrogram leaf order (or optimal leaf ordering). Deterministic. **Also** write a diagnostic helper `skill_correlation_report(train_df)` that returns the mean absolute off-diagonal correlation and saves a heatmap to `artifacts/skill_corr.png`. Print the mean value.

**M3.5 Experiments (`experiments.py`).** `linear_svr_coefficients`: standardized features, `SVR(kernel="linear")` with sensible default C and epsilon, coefficients mapped to feature names. `run_shuffled_control`: for the clustered order and `n_shuffles` seeded random orders, call `train_eval_fn(order)`, return a DataFrame with order, score, and a summary row (mean and std over shuffles).

**M3.6 Mark it clearly.** Set `STAND_IN = True`. Put a banner comment at the top of every file in `src/piano/daniel/`: `# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.` Make `piano.daniel.data.load_clean` print a one-line warning `[STAND-IN] using stand-in pipeline, fingerprint=...` the first time it is called in a process.

**M3.7 Verify.** Run `pytest tests/contract -q`. Everything must pass. Also run the pipeline twice and confirm identical fingerprints.

**GATE 3:** report test results, the split fingerprint, the cleaning report summary, and the **mean absolute skill correlation**. If that mean is below about 0.1, say so plainly: it means the skill columns are nearly independent and the correlation-based ordering is close to arbitrary, which matters for the CNN's story. This is a finding to carry into Part 2, not a reason to stop.

---

## Phase 4: Make the swap painless

On `daniel/stand-in`:

**M4.1 `scripts/swap_in_daniel.sh <git-ref>`:** a short, safe bash script that (1) refuses to run with a dirty working tree, (2) runs `git checkout <git-ref> -- src/piano/daniel artifacts/splits.json`, (3) runs `pytest tests/contract -q`, (4) prints the new split fingerprint and whether `STAND_IN` is now `False`, (5) prints a reminder to re-run all of Part 2 because results will change.

**M4.2 `SWAP_GUIDE.md`:** plain-language steps for me and for Daniel:
- Daniel's code must live in `src/piano/daniel/` and expose the contract in `CONTRACT.md` (re-export in `__init__.py` if his names differ; a thin `adapter.py` is fine).
- He must write `artifacts/splits.json` in the same format so every teammate uses the same partition. If his fingerprint differs from the stand-in's, his split wins and all my results get regenerated.
- How to do the swap: Daniel pushes branch `daniel/real`; I run `scripts/swap_in_daniel.sh daniel/real`, and if tests fail, the failing test names tell exactly which contract item differs.
- How to go back: `git checkout daniel/stand-in -- src/piano/daniel artifacts/splits.json`.

**M4.3 `README.md`:** a 15-line overview: project, branch map, how to run tests, what is a stand-in, where Part 2 picks up.

**M4.4 Branches.** Tag the stand-in `stand-in-v1`. Create `zoey/models` **from `daniel/stand-in`** and leave me checked out on it. Part 2 runs there. Confirm with `git branch -vv`.

Branch map to print at the end:

```
main                scaffold + CONTRACT + contract tests (stubs)
daniel/stand-in     working stand-in for src/piano/daniel/     (tag stand-in-v1)
zoey/models         my work (Part 2), branched from stand-in
daniel/real         (future) Daniel's real code
```

**GATE 4 (final):** show `git branch -vv`, `git log --oneline` for each branch, the passing contract tests, and the swap-script `--help` or usage output. Then tell me to open `Project_Piano_2.md`.