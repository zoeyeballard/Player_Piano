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

## Hussain contract

```python
# src/piano/hussain/__init__.py
STAND_IN: bool                 # False: Hussain's evaluation/analysis are real implementations
EVALUATION_STAND_IN: bool      # False
ANALYSIS_STAND_IN: bool        # False
METRICS_STAND_IN: bool         # True: legacy metrics.py is Zoey-authored
CONV_BRANCH_STAND_IN: bool     # True: legacy CNN branch is Zoey-authored
LEGACY_STAND_IN: bool          # True when either legacy component is a stand-in

# src/piano/hussain/metrics.py
def rmse(y_true, y_pred) -> float
def mae(y_true, y_pred) -> float
def r2(y_true, y_pred) -> float
def evaluate_all(y_true, y_pred) -> dict
def mean_predictor_baseline(y_train, y_eval) -> dict
def bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=2000, alpha=0.05, seed=SEED) -> dict

# src/piano/hussain/conv_branch.py
class ConvBranch(torch.nn.Module):
    def __init__(n_skills=10, n_filters=16, kernel_size=3, out_dim=32, dropout=0.1): ...
    def forward(x_skills): ...
```

Other Hussain files may write `artifacts/hussain/selected_conv.json` with optional conv hyperparameters
and epochs/lr fields. Present keys override matching values in the Zoey CNN configuration.

## Zoey API

```python
# src/piano/zoey/data_access.py
def load_all() -> tuple[pd.DataFrame, Splits]
def pool_df(df, splits) -> pd.DataFrame
@dataclass
class FoldData: train: FeatureSet; val: FeatureSet; skill_order: list[str]; train_ids: np.ndarray; val_ids: np.ndarray
def fold_features(df, splits, fold_i, order_mode="clustered", skill_order=None, shuffle_seed=0) -> FoldData

# src/piano/zoey/piano_net.py
@dataclass
class CNNConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100
    dense_hidden: tuple = (64, 32)
    dense_dropout: float = 0.1
    head_hidden: int = 32
    conv_n_filters: int = 16
    conv_kernel_size: int = 3
    conv_out_dim: int = 32
    conv_dropout: float = 0.1

def load_selected_cnn_config() -> CNNConfig

# src/piano/zoey/cnn_tuning.py
@dataclass
class CVResult:
    per_seed_fold_rmse: np.ndarray
    mean_rmse: float
    sd_rmse: float
    oof_pred: np.ndarray
    oof_row_ids: np.ndarray

def cv_cnn(cfg, df, splits, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> CVResult
def cv_curves(cfg, df, splits, max_epochs=150, seeds=(0,), order_mode="clustered", skill_order=None, shuffle_seed=0) -> dict
def best_epoch_from_curves(curves, smooth=5) -> tuple[int, float]

# src/piano/zoey/predict.py
def load_final_models() -> "FinalModels"
def predict_svr(models, df_rows, kernel="rbf") -> np.ndarray
def predict_cnn(models, df_rows) -> np.ndarray

# src/piano/test_guard.py
def load_test_once(df, splits, confirm_final=False, force=False) -> pd.DataFrame
```

## Zoey API, MLP additions

These additions do not change the existing Zoey API signatures.

```python
# src/piano/zoey/mlp_net.py
@dataclass
class MLPConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 100
    hidden: tuple = (64, 32)
    dropout: float = 0.1

def load_selected_mlp_config() -> MLPConfig

# src/piano/zoey/mlp_tuning.py
def cv_mlp(cfg, df, splits, seeds=(0,)) -> CVResult
def cv_mlp_curves(cfg, df, splits, max_epochs=150, seeds=(0,)) -> dict

# src/piano/zoey/predict.py
def predict_mlp(models, df_rows) -> np.ndarray
    # Shape (n_seeds, n_rows); outputs are in [0, 1].

# artifacts/zoey/models/manifest.json
designated_neural: "mlp" | "cnn"
decision_rule_commit_hash: str
selected_mlp: MLPConfig
```
