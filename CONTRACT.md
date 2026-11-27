# Player Piano Daniel Pipeline Contract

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
def compute_skill_order(train_df) -> list[str]               # correlation-based clustering order; permutation of 10 skills; deterministic; features only, never target
def shuffled_skill_order(seed: int) -> list[str]             # seeded random permutation of the 10 skills

# src/piano/daniel/experiments.py
def linear_svr_coefficients(train_df) -> pd.DataFrame        # feature, coefficient, sorted by |coefficient|
def run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED) -> pd.DataFrame
    """train_eval_fn(skill_order: list[str]) -> float (CV RMSE). Returns clustered vs shuffled results."""

# src/piano/daniel/__init__.py
STAND_IN: bool                                               # True for stand-in, False for Daniel's real code
```

## Swapping in the real implementation

Daniel's code must live under `src/piano/daniel/` and satisfy this contract. If module names
differ, re-export the contract functions from `src/piano/daniel/__init__.py` or provide
`src/piano/daniel/adapter.py`. Daniel must also produce `artifacts/splits.json` in the same
format. Detailed swap steps are maintained in `SWAP_GUIDE.md` during Phase 4.
