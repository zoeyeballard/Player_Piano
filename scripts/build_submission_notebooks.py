"""Generate the three self-contained submission notebooks."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "submission"
OUT.mkdir(parents=True, exist_ok=True)

SETUP = r'''
import os
import json
import random
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.cluster.hierarchy as hierarchy
import scipy.stats as stats
import sklearn
import torch
import nbformat
import seaborn as sns
from IPython.display import display, Markdown
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
NEURAL_SEEDS = (0, 1, 2, 3, 4)
MODE = os.environ.get("MODE", "FAST").upper()
if MODE not in {"FAST", "FULL"}:
    raise ValueError("MODE must be FAST or FULL")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(1)
STARTED_AT = time.perf_counter()
EXPECTED_SECONDS = {"FAST": 600, "FULL": 4800}

print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | pandas {pd.__version__}")
print(f"scikit-learn {sklearn.__version__} | SciPy {scipy.__version__} | PyTorch {torch.__version__}")
print(f"MODE={MODE}; expected duration about {EXPECTED_SECONDS[MODE] / 60:g} minutes; device={DEVICE}")
ROOT_DIR = Path.cwd()
if ROOT_DIR.name == "submission" and ROOT_DIR.parent.name == "notebooks":
    ROOT_DIR = ROOT_DIR.parent.parent
FIGURE_DIR = ROOT_DIR / "report_figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    return value

def write_report_numbers(notebook_key, sections, source_cell):
    report_path = ROOT_DIR / "report_numbers.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        existing = {}
    notebook_data = {}
    existing[notebook_key] = notebook_data
    for section, record in sections.items():
        split_label = record["split_label"]
        quantities = {}
        def flatten(prefix, value):
            if isinstance(value, dict):
                for key, item in value.items():
                    flatten(f"{prefix}.{key}" if prefix else str(key), item)
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    flatten(f"{prefix}[{index}]", item)
            else:
                quantities[prefix] = {
                    "value": _json_safe(value),
                    "split_label": split_label,
                    "source_cell": source_cell,
                }
        flatten("", record["values"])
        notebook_data[section] = quantities
    temp_path = report_path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(existing, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp_path.replace(report_path)

SEARCH_DIRS = [Path.cwd()]
SEARCH_DIRS.extend(
    parent for parent in Path.cwd().parents
    if parent not in SEARCH_DIRS
)
DATA_CANDIDATES = [
    candidate
    for directory in SEARCH_DIRS
    for candidate in (
        directory / "AI_Impact_on_Jobs_2030.csv",
        directory / "data" / "raw" / "AI_Impact_on_Jobs_2030.csv",
    )
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), None)
if DATA_PATH is None:
    try:
        import kagglehub
        downloaded = Path(kagglehub.dataset_download("khushikyad001/ai-impact-on-jobs-2030"))
        csv_candidates = sorted(downloaded.rglob("AI_Impact_on_Jobs_2030.csv"))
        if not csv_candidates:
            raise FileNotFoundError("The downloaded dataset did not contain the expected CSV.")
        DATA_PATH = csv_candidates[0]
    except Exception as exc:
        raise FileNotFoundError(
            "Dataset unavailable. Place AI_Impact_on_Jobs_2030.csv in the notebook "
            "directory or ./data/raw/, or configure Kaggle access and install kagglehub."
        ) from exc
if DATA_PATH.name == "AI_Impact_on_Jobs_2030.csv" and DATA_PATH.parent.name == "raw":
    DATA_SOURCE_LABEL = "data/raw directory"
elif DATA_PATH == DATA_CANDIDATES[0]:
    DATA_SOURCE_LABEL = "notebook directory"
else:
    DATA_SOURCE_LABEL = "KaggleHub download"
print(f"Data source type: {DATA_SOURCE_LABEL}")
'''

DATA_CODE = r'''
TARGET = "Automation_Probability_2030"
JOB_TITLE = "Job_Title"
RISK = "Risk_Category"
EDUCATION = "Education_Level"
EDUCATION_ORDER = ["High School", "Bachelor's", "Master's", "PhD"]
SKILLS = [f"Skill_{i}" for i in range(1, 11)]
TAB_FEATURES = [
    "Average_Salary", "Years_Experience", EDUCATION,
    "AI_Exposure_Index", "Tech_Growth_Factor",
]
FEATURES = TAB_FEATURES + SKILLS
RISK_ORDER = ["Low", "Medium", "High"]

def load_clean(csv_path):
    frame = pd.read_csv(csv_path)
    frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int64))
    for column in [JOB_TITLE, EDUCATION, RISK]:
        frame[column] = frame[column].astype("string").str.strip().astype(object)
    numeric = [c for c in FEATURES if c != EDUCATION] + [TARGET]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    required = FEATURES + [TARGET, RISK]
    frame = frame.dropna(subset=required)
    frame = frame[frame[EDUCATION].isin(EDUCATION_ORDER)]
    frame = frame[frame[RISK].isin(RISK_ORDER)]
    frame = frame[frame[TARGET].between(0, 1)]
    record_cols = [c for c in frame.columns if c != "row_id"]
    frame = frame.sort_values("row_id").drop_duplicates(subset=record_cols, keep="first")
    return frame.reset_index(drop=True)

def fingerprint(test_ids, folds):
    import hashlib
    digest = hashlib.sha256()
    digest.update(b"test:" + ",".join(map(str, np.sort(test_ids))).encode())
    for index, fold in enumerate(folds):
        digest.update(f"|fold{index}:".encode())
        digest.update(",".join(map(str, np.sort(fold["val_idx"]))).encode())
    return digest.hexdigest()[:12]

def make_splits(frame, seed=SEED, test_size=0.2, n_folds=5):
    frame = frame.sort_values("row_id").reset_index(drop=True)
    ids = frame["row_id"].to_numpy(dtype=np.int64)
    pool_ids, test_ids = train_test_split(
        ids, test_size=test_size, stratify=frame[RISK].to_numpy(), random_state=seed
    )
    pool_ids = np.sort(pool_ids)
    test_ids = np.sort(test_ids)
    pool_risk = frame.set_index("row_id").loc[pool_ids, RISK].to_numpy()
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_pos, val_pos in splitter.split(pool_ids, pool_risk):
        folds.append({
            "train_idx": np.sort(pool_ids[train_pos]),
            "val_idx": np.sort(pool_ids[val_pos]),
        })
    return {
        "test_idx": test_ids,
        "folds": folds,
        "seed": seed,
        "fingerprint": fingerprint(test_ids, folds),
    }

def rows_by_id(frame, row_ids):
    selected = frame[frame["row_id"].isin(np.asarray(row_ids))].sort_values("row_id").reset_index(drop=True)
    if len(selected) != len(np.unique(row_ids)):
        raise KeyError("Some requested row_ids are missing.")
    return selected

class Preprocessor:
    def __init__(self, skill_order=None, include_job_title=False):
        self.skill_order = list(SKILLS if skill_order is None else skill_order)
        if sorted(self.skill_order) != sorted(SKILLS) or len(set(self.skill_order)) != len(SKILLS):
            raise ValueError("skill_order must be a permutation of all ten skills.")
        self.include_job_title = include_job_title

    def _tab_raw(self, frame):
        columns = []
        education_map = {name: index for index, name in enumerate(EDUCATION_ORDER)}
        for name in TAB_FEATURES:
            if name == EDUCATION:
                values = frame[name].map(education_map)
                if values.isna().any():
                    raise ValueError("Unknown education level.")
                columns.append(values.to_numpy(dtype=np.float64))
            else:
                columns.append(frame[name].to_numpy(dtype=np.float64))
        return np.column_stack(columns)

    def _title_raw(self, frame):
        titles = frame[JOB_TITLE].astype(str).to_numpy()
        return (titles[:, None] == np.asarray(self.job_titles_)[None, :]).astype(np.float64)

    def fit(self, train_frame):
        self.tab_scaler_ = StandardScaler().fit(self._tab_raw(train_frame))
        self.skill_scaler_ = StandardScaler().fit(train_frame[self.skill_order].to_numpy(dtype=np.float64))
        self.job_titles_ = sorted(train_frame[JOB_TITLE].astype(str).unique()) if self.include_job_title else []
        if self.include_job_title:
            self.job_scaler_ = StandardScaler().fit(self._title_raw(train_frame))
        self.tab_names_ = list(TAB_FEATURES)
        return self

    def transform(self, frame):
        if not hasattr(self, "tab_scaler_"):
            raise RuntimeError("Fit the preprocessor on training data first.")
        tab = self.tab_scaler_.transform(self._tab_raw(frame))
        if self.include_job_title:
            tab = np.concatenate([tab, self.job_scaler_.transform(self._title_raw(frame))], axis=1)
        skills = self.skill_scaler_.transform(frame[self.skill_order].to_numpy(dtype=np.float64))
        return {
            "X_tab": tab.astype(np.float32),
            "X_skills": skills.astype(np.float32),
            "X_all": np.concatenate([tab, skills], axis=1).astype(np.float32),
            "y": frame[TARGET].to_numpy(dtype=np.float32),
            "tab_names": self.tab_names_ + [f"{JOB_TITLE}={name}" for name in self.job_titles_],
            "skill_names": list(self.skill_order),
        }

def compute_skill_order(train_frame):
    corr = train_frame[SKILLS].astype(np.float64).corr().to_numpy()
    corr = np.nan_to_num(corr, nan=0.0)
    distance = 1.0 - np.abs(corr)
    np.fill_diagonal(distance, 0)
    distance = (distance + distance.T) / 2
    condensed = scipy.spatial.distance.squareform(np.clip(distance, 0, None), checks=False)
    tree = hierarchy.linkage(condensed, method="average")
    tree = hierarchy.optimal_leaf_ordering(tree, condensed)
    return [SKILLS[i] for i in hierarchy.leaves_list(tree)]

def fold_features(frame, splits, fold_i, order_mode="clustered", skill_order=None):
    fold = splits["folds"][fold_i]
    train_frame = rows_by_id(frame, fold["train_idx"])
    val_frame = rows_by_id(frame, fold["val_idx"])
    if skill_order is not None:
        order = list(skill_order)
    elif order_mode == "clustered":
        order = compute_skill_order(train_frame)
    elif order_mode == "natural":
        order = list(SKILLS)
    else:
        raise ValueError("order_mode must be clustered or natural.")
    prep = Preprocessor(order).fit(train_frame)
    return {
        "train": prep.transform(train_frame),
        "val": prep.transform(val_frame),
        "skill_order": order,
        "train_ids": fold["train_idx"].copy(),
        "val_ids": fold["val_idx"].copy(),
        "train_frame": train_frame,
        "val_frame": val_frame,
    }

df = load_clean(DATA_PATH)
splits = make_splits(df)
assert len(df) == 3000, f"Expected 3000 cleaned rows, got {len(df)}"
assert len(splits["test_idx"]) == 600
assert splits["fingerprint"] == "ac599db668cc", splits["fingerprint"]
test_ids = set(splits["test_idx"].tolist())
for fold in splits["folds"]:
    assert not test_ids.intersection(fold["train_idx"].tolist())
    assert not test_ids.intersection(fold["val_idx"].tolist())
pool_ids = np.sort(np.concatenate([fold["val_idx"] for fold in splits["folds"]]))
pool = rows_by_id(df, pool_ids)
assert len(pool) == 2400
print(f"Rows={len(df)}; pool={len(pool)}; test={len(splits['test_idx'])}; fingerprint={splits['fingerprint']}")
'''

MLP_CODE = r'''
def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden=(64, 64, 32), dropout=0.7):
        super().__init__()
        layers = []
        width = in_dim
        for next_width in hidden:
            layers.extend([torch.nn.Linear(width, next_width), torch.nn.ReLU(), torch.nn.Dropout(dropout)])
            width = next_width
        layers.extend([torch.nn.Linear(width, 1), torch.nn.Sigmoid()])
        self.network = torch.nn.Sequential(*layers)

    def forward(self, values):
        return self.network(values).squeeze(1)

def fit_mlp(train_fs, hidden=(64, 64, 32), dropout=0.7, lr=1e-4,
            weight_decay=1e-4, batch_size=64, epochs=458, seed=0):
    seed_everything(seed)
    model = MLP(train_fs["X_all"].shape[1], hidden=hidden, dropout=dropout).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.as_tensor(train_fs["X_all"], dtype=torch.float32)
    y = torch.as_tensor(train_fs["y"], dtype=torch.float32)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y), generator=generator)
        for start in range(0, len(y), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x[batch].to(DEVICE))
            loss = loss_fn(pred, y[batch].to(DEVICE))
            loss.backward()
            optimizer.step()
    model.eval()
    return model

def predict_mlp(model, feature_set):
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(feature_set["X_all"], dtype=torch.float32).to(DEVICE))
    return pred.detach().cpu().numpy().astype(np.float64)

def score(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
'''


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source):
    return nbf.v4.new_code_cell(source.strip())


def save_notebook(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python"}
    nbf.write(notebook, OUT / name)


def setup_for_runtime(fast_seconds, full_seconds):
    return SETUP.replace(
        'EXPECTED_SECONDS = {"FAST": 600, "FULL": 4800}',
        f'EXPECTED_SECONDS = {{"FAST": {fast_seconds}, "FULL": {full_seconds}}}',
    )


def notebook_01():
    cells = [
        md("""
# 01 — Data, Splits, and Signal Diagnostics

**Purpose:** establish reproducible data cleaning, the fixed split, leakage-safe preprocessing, and pool-only signal diagnostics.  
**Owners:** Daniel (data and splits), project team (diagnostics).  
**How to run:** from the repository root, install `requirements_notebooks.txt`, place `AI_Impact_on_Jobs_2030.csv` in `data/raw/` (or beside the notebook), leave `MODE=FAST` (default) or set `MODE=FULL` to rerun reduced tuning in notebook 02, then run notebooks 01, 02, and 03 in that order.
The default run takes about 2 minutes. All diagnostic analyses use the training/validation pool or CV OOF only.
"""),
        code(setup_for_runtime(120, 120)),
        code(DATA_CODE),
        md("## Data source, cleaning, and split [POOL, diagnostic]"),
        code(r'''
cleaning_report = pd.DataFrame([{
    "raw_rows": pd.read_csv(DATA_PATH).shape[0],
    "clean_rows": len(df),
    "removed_rows": pd.read_csv(DATA_PATH).shape[0] - len(df),
    "columns": df.shape[1] - 1,
}])
display(cleaning_report)
fold_table = pd.DataFrame([
    {"fold": i + 1, "train_rows": len(fold["train_idx"]), "validation_rows": len(fold["val_idx"])}
    for i, fold in enumerate(splits["folds"])
])
display(fold_table)
print(f"[POOL, diagnostic] Fixed fingerprint: {splits['fingerprint']}")
'''),
        md("## Leakage-safe preprocessing and skill structure [POOL, diagnostic]"),
        code(r'''
fold0 = fold_features(df, splits, 0, order_mode="clustered")
print("Training feature shape:", fold0["train"]["X_all"].shape)
print("Validation feature shape:", fold0["val"]["X_all"].shape)
print("Skill order (fold 1 training data only):", fold0["skill_order"])
assert not set(fold0["train_ids"]).intersection(fold0["val_ids"])

pearson = pool[SKILLS].corr(method="pearson")
spearman = pool[SKILLS].corr(method="spearman")
mask = ~np.eye(len(SKILLS), dtype=bool)
mean_abs_pearson = float(np.abs(pearson.to_numpy()[mask]).mean())
mean_abs_spearman = float(np.abs(spearman.to_numpy()[mask]).mean())
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.heatmap(pearson, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
sns.heatmap(spearman, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
axes[0].set_title("Pearson skill correlations [POOL, diagnostic]")
axes[1].set_title("Spearman skill correlations [POOL, diagnostic]")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "skill_correlations.png", dpi=300)
plt.show()
print(f"Mean absolute off-diagonal correlations [POOL, diagnostic]: Pearson={mean_abs_pearson:.6f}; Spearman={mean_abs_spearman:.6f}")
'''),
        md("## Linear SVR coefficients and fold stability [CV OOF]"),
        code(r'''
coefficient_frames = []
for fold_i in range(len(splits["folds"])):
    fold_data = fold_features(df, splits, fold_i, order_mode="natural")
    model = SVR(kernel="linear", C=0.1, epsilon=0.1)
    model.fit(fold_data["train"]["X_all"], fold_data["train"]["y"])
    names = fold_data["train"]["tab_names"] + fold_data["train"]["skill_names"]
    coefficient_frames.append(pd.DataFrame({"feature": names, "coefficient": model.coef_.ravel(), "fold": fold_i + 1}))
coefficients = pd.concat(coefficient_frames, ignore_index=True)
coefficient_summary = coefficients.groupby("feature")["coefficient"].agg(["mean", "std"]).assign(
    mean_abs=lambda x: x["mean"].abs()
).sort_values("mean_abs", ascending=False)
display(coefficient_summary)
'''),
        md("## Target structure and category ranges [POOL, diagnostic]"),
        code(r'''
target = pool[TARGET].to_numpy(dtype=np.float64)
quantiles = pool[TARGET].quantile([0, .05, .25, .50, .75, .95, 1]).rename_axis("quantile").reset_index(name="target")
risk_summary = pool.groupby(RISK)[TARGET].agg(["count", "min", "max", "mean", "std"]).reindex(RISK_ORDER)
display(quantiles)
display(risk_summary)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(target, bins=30, edgecolor="black")
ax.set(title="Target distribution [POOL, diagnostic]", xlabel=TARGET, ylabel="Rows")
fig.tight_layout()
fig.savefig(FIGURE_DIR / "target_distribution.png", dpi=300)
plt.show()
'''),
        md("## Univariate feature screen [POOL, diagnostic]"),
        code(r'''
screen_features = pool[FEATURES].copy()
screen_features[EDUCATION] = screen_features[EDUCATION].map({name: i for i, name in enumerate(EDUCATION_ORDER)})
y_pool = pool[TARGET].to_numpy(dtype=np.float64)
mi = mutual_info_regression(screen_features.to_numpy(dtype=np.float64), y_pool, random_state=SEED)
rng = np.random.default_rng(SEED)
screen_rows = []
bootstrap_count = 2000
for feature, mi_value in zip(FEATURES, mi):
    x = screen_features[feature].to_numpy(dtype=np.float64)
    pearson_value = stats.pearsonr(x, y_pool).statistic
    spearman_value = stats.spearmanr(x, y_pool).statistic
    pboot, sboot = np.empty(bootstrap_count), np.empty(bootstrap_count)
    for batch_start in range(0, bootstrap_count, 100):
        batch_end = min(batch_start + 100, bootstrap_count)
        ix = rng.integers(0, len(y_pool), size=(batch_end - batch_start, len(y_pool)))
        x_sample, y_sample = x[ix], y_pool[ix]
        x_centered = x_sample - x_sample.mean(axis=1, keepdims=True)
        y_centered = y_sample - y_sample.mean(axis=1, keepdims=True)
        pboot[batch_start:batch_end] = np.sum(x_centered * y_centered, axis=1) / np.sqrt(
            np.sum(x_centered**2, axis=1) * np.sum(y_centered**2, axis=1)
        )
        rank_x = stats.rankdata(x_sample, axis=1)
        rank_y = stats.rankdata(y_sample, axis=1)
        rank_x -= rank_x.mean(axis=1, keepdims=True)
        rank_y -= rank_y.mean(axis=1, keepdims=True)
        sboot[batch_start:batch_end] = np.sum(rank_x * rank_y, axis=1) / np.sqrt(
            np.sum(rank_x**2, axis=1) * np.sum(rank_y**2, axis=1)
        )
    screen_rows.append({
        "feature": feature, "pearson": pearson_value,
        "pearson_lo": np.quantile(pboot, .025), "pearson_hi": np.quantile(pboot, .975),
        "spearman": spearman_value, "spearman_lo": np.quantile(sboot, .025),
        "spearman_hi": np.quantile(sboot, .975), "mutual_information": mi_value,
    })
screen = pd.DataFrame(screen_rows)
display(screen.sort_values("spearman", key=np.abs, ascending=False))
'''),
        md("## Job title as a post-hoc candidate signal [POOL, diagnostic]"),
        code(r'''
title_summary = pool.groupby(JOB_TITLE)[TARGET].agg(["count", "mean", "std"]).sort_values("mean")
grand_mean = y_pool.mean()
ss_between = sum(len(group) * (group[TARGET].mean() - grand_mean) ** 2 for _, group in pool.groupby(JOB_TITLE))
eta_squared = float(ss_between / np.sum((y_pool - grand_mean) ** 2))
anova = stats.f_oneway(*(g[TARGET].to_numpy() for _, g in pool.groupby(JOB_TITLE)))
within_sd = float(np.sqrt(np.average(title_summary["std"].dropna() ** 2, weights=title_summary.loc[title_summary["std"].notna(), "count"] - 1)))
display(title_summary)
print(f"[POOL, diagnostic] distinct titles={pool[JOB_TITLE].nunique()}, eta-squared={eta_squared:.6f}, ANOVA F={anova.statistic:.3f}, p={anova.pvalue:.3e}")
print(f"[POOL, diagnostic] within-title SD={within_sd:.6f}; overall target SD={pool[TARGET].std(ddof=1):.6f}")
'''),
        md("## Label-permutation baselines [CV OOF]"),
        code(MLP_CODE),
        code(r'''
RBF_PARAMS = {"kernel": "rbf", "C": 0.31622776601683794, "epsilon": 0.0075, "gamma": 0.0001}
svr_fold_cache = [fold_features(df, splits, fold_i, order_mode="clustered") for fold_i in range(len(splits["folds"]))]
def svr_cv_rmse(target_permutation=False, rng=None):
    fold_scores = []
    for f in svr_fold_cache:
        train_y = f["train"]["y"]
        if target_permutation:
            train_y = rng.permutation(train_y)
        model = SVR(**RBF_PARAMS).fit(f["train"]["X_all"], train_y)
        fold_scores.append(np.sqrt(mean_squared_error(f["val"]["y"], model.predict(f["val"]["X_all"]))))
    return float(np.mean(fold_scores))

real_svr_rmse = svr_cv_rmse()
rng = np.random.default_rng(SEED)
permuted_svr_rmse = np.array([svr_cv_rmse(True, rng) for _ in range(50)])
svr_permutation_k = int(np.count_nonzero(permuted_svr_rmse <= real_svr_rmse))
svr_permutation_n = len(permuted_svr_rmse)
svr_permutation_p = (1 + svr_permutation_k) / (1 + svr_permutation_n)
print(f"[CV OOF] RBF-SVR real RMSE={real_svr_rmse:.6f}; permutation p={svr_permutation_p:.3f} ({svr_permutation_k}/{svr_permutation_n} null RMSEs at or below observed)")

mlp_cfg = {"hidden": (64, 64, 32), "dropout": .7, "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 64}
mlp_fold_cache = [fold_features(df, splits, fold_i, order_mode="natural") for fold_i in range(len(splits["folds"]))]
def mlp_cv_rmse(target_permutation=False, rng=None):
    scores = []
    for f in mlp_fold_cache:
        train_fs = dict(f["train"])
        if target_permutation:
            train_fs["y"] = rng.permutation(train_fs["y"])
        net = fit_mlp(train_fs, **mlp_cfg, epochs=50, seed=0)
        scores.append(np.sqrt(mean_squared_error(f["val"]["y"], predict_mlp(net, f["val"]))))
    return float(np.mean(scores))

real_mlp_rmse = mlp_cv_rmse()
permuted_mlp_rmse = np.array([mlp_cv_rmse(True, rng) for _ in range(10)])
mlp_permutation_k = int(np.count_nonzero(permuted_mlp_rmse <= real_mlp_rmse))
mlp_permutation_n = len(permuted_mlp_rmse)
mlp_permutation_p = (1 + mlp_permutation_k) / (1 + mlp_permutation_n)
print(f"[CV OOF] MLP (50 epochs) real RMSE={real_mlp_rmse:.6f}; permutation p={mlp_permutation_p:.3f} ({mlp_permutation_k}/{mlp_permutation_n} null RMSEs at or below observed)")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(permuted_svr_rmse, bins=10); axes[0].axvline(real_svr_rmse, color="red"); axes[0].set(title="RBF-SVR permutation [CV OOF]", xlabel="RMSE", ylabel="Count")
axes[1].hist(permuted_mlp_rmse, bins=10); axes[1].axvline(real_mlp_rmse, color="red"); axes[1].set(title="MLP permutation [CV OOF]", xlabel="RMSE", ylabel="Count")
fig.tight_layout(); fig.savefig(FIGURE_DIR / "permutation_baselines.png", dpi=300); plt.show()
'''),
        md("## Flexible models and title-inclusive post-hoc models [CV OOF]"),
        code(r'''
def flexible_cv(include_title=False):
    results = []
    constructors = [
        ("RandomForest", lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=SEED, n_jobs=-1)),
        ("GradientBoosting", lambda: GradientBoostingRegressor(n_estimators=150, learning_rate=.05, max_depth=2, random_state=SEED)),
    ]
    if include_title:
        constructors.insert(0, ("RBF_SVR", lambda: SVR(**RBF_PARAMS)))
    for name, constructor in constructors:
        fold_rmse, fold_r2 = [], []
        for fold in splits["folds"]:
            train = rows_by_id(df, fold["train_idx"])
            val = rows_by_id(df, fold["val_idx"])
            prep = Preprocessor(include_job_title=include_title).fit(train)
            train_fs, val_fs = prep.transform(train), prep.transform(val)
            model = constructor().fit(train_fs["X_all"], train_fs["y"])
            pred = model.predict(val_fs["X_all"])
            fold_rmse.append(np.sqrt(mean_squared_error(val_fs["y"], pred)))
            fold_r2.append(r2_score(val_fs["y"], pred))
        results.append({"model": name, "cv_rmse": np.mean(fold_rmse), "cv_r2": np.mean(fold_r2), "rmse_sd": np.std(fold_rmse, ddof=1)})
    return pd.DataFrame(results)

flexible_results = flexible_cv(False)
posthoc_results = flexible_cv(True)
posthoc_results["model"] = posthoc_results["model"] + "_with_Job_Title"
display(pd.concat([flexible_results, posthoc_results], ignore_index=True))
print("The title-inclusive analysis is post hoc, CV-only, and does not replace the registered feature comparison.")
'''),
        md("## Reference checks and run summary"),
        code(r'''
checks = pd.DataFrame([
    {"quantity": "pool rows", "this_run": len(pool), "reference": 2400, "tolerance": 0},
    {"quantity": "split fingerprint", "this_run": splits["fingerprint"], "reference": "ac599db668cc", "tolerance": ""},
])
checks["pass"] = [
    abs(row.this_run - row.reference) <= row.tolerance if isinstance(row.this_run, (int, float, np.number)) else row.this_run == row.reference
    for row in checks.itertuples()
]
display(checks)
report_numbers = {
    "dataset_and_split": {
        "split_label": "full cleaned dataset and fixed train/test split",
        "values": {
            "rows": len(df), "pool_rows": len(pool), "test_rows": len(splits["test_idx"]),
            "fingerprint": splits["fingerprint"], "seed": SEED,
        },
    },
    "skill_correlations": {
        "split_label": "POOL, diagnostic",
        "values": {
            "mean_abs_pearson": mean_abs_pearson,
            "mean_abs_spearman": mean_abs_spearman,
        },
    },
    "diagnostics": {
        "split_label": "POOL diagnostic and CV OOF",
        "values": {
            "cleaning": cleaning_report.to_dict(orient="records"),
            "risk_summary": risk_summary.reset_index().to_dict(orient="records"),
            "target_quantiles": quantiles.to_dict(orient="records"),
            "univariate_screen": screen.to_dict(orient="records"),
            "job_title": {
                "levels": int(pool[JOB_TITLE].nunique()),
                "eta_squared": eta_squared,
                "anova_f": float(anova.statistic),
                "anova_p": float(anova.pvalue),
            },
            "permutation": {
                "rbf_cv_rmse": real_svr_rmse,
                "rbf_permutation_k": svr_permutation_k,
                "rbf_permutation_n": svr_permutation_n,
                "rbf_permutation_p": svr_permutation_p,
                "mlp_50_epoch_cv_rmse": real_mlp_rmse,
                "mlp_permutation_k": mlp_permutation_k,
                "mlp_permutation_n": mlp_permutation_n,
                "mlp_permutation_p": mlp_permutation_p,
            },
            "flexible_cv": flexible_results.to_dict(orient="records"),
            "title_inclusive_posthoc_cv": posthoc_results.to_dict(orient="records"),
        },
    },
}
write_report_numbers("notebook_01", report_numbers, 21)
print(f"Notebook 01 elapsed seconds: {time.perf_counter() - STARTED_AT:.2f}")
'''),
    ]
    save_notebook("01_data_splits_and_signal_diagnostics.ipynb", cells)


def notebook_02():
    sweep_filenames = [
        "svr_cv_results.csv",
        "mlp_arch_cv_results.csv",
        "mlp_lr_cv_results.csv",
        "mlp_wd_cv_results.csv",
    ]
    embedded_sweep_csvs = {
        filename: (ROOT / "results" / filename).read_text(encoding="utf-8-sig")
        for filename in sweep_filenames
    }
    embedded_curve_png = (ROOT / "artifacts" / "zoey" / "mlp_curves.png").read_bytes().hex()
    cells = [
        md("""
# 02 — Models and Cross-Validation

**Purpose:** run the frozen RBF SVR and selected MLP configurations on the fixed pool folds, compare OOF results, and show paired uncertainty.  
**Owner:** Zoey.  
**How to run:** from the repository root, install `requirements_notebooks.txt`, place the CSV in `data/raw/` (or beside the notebook), leave `MODE=FAST` (default) or set `MODE=FULL` to rerun reduced tuning, then run notebooks 01, 02, and 03 in that order. This notebook takes about 4 minutes in FAST mode; FULL takes longer. Sweep tables and the FAST learning-curve image are embedded, so no `results/` folder is needed to run this notebook.
**Models in scope:** RBF/linear SVR and MLP only.
"""),
        code(setup_for_runtime(240, 4800)),
        code(DATA_CODE),
        md("## Frozen configurations and model functions"),
        code(MLP_CODE),
        code(r'''
SELECTED_RBF = {"kernel": "rbf", "C": 0.31622776601683794, "epsilon": 0.0075, "gamma": 0.0001}
SELECTED_LINEAR = {"kernel": "linear", "C": 0.1, "epsilon": 0.1}
SELECTED_MLP = {"lr": 1e-4, "weight_decay": 1e-4, "batch_size": 64, "epochs": 458, "hidden": (64, 64, 32), "dropout": 0.7}
print("Frozen SVR settings:", SELECTED_RBF, SELECTED_LINEAR)
print("Frozen MLP settings:", SELECTED_MLP)
'''),
        md("## Frozen SVR cross-validation [CV OOF]"),
        code(r'''
def cv_svr(params):
    fold_rows, predictions, truth, row_ids = [], [], [], []
    for fold_i in range(len(splits["folds"])):
        f = fold_features(df, splits, fold_i, order_mode="clustered")
        model = SVR(**params).fit(f["train"]["X_all"], f["train"]["y"])
        pred = model.predict(f["val"]["X_all"])
        fold_rows.append(score(f["val"]["y"], pred))
        predictions.extend(pred.tolist())
        truth.extend(f["val"]["y"].tolist())
        row_ids.extend(f["val_ids"].tolist())
    order = np.argsort(row_ids)
    return pd.DataFrame(fold_rows), np.asarray(row_ids)[order], np.asarray(truth)[order], np.asarray(predictions)[order]

rbf_folds, svr_ids, svr_truth, rbf_oof = cv_svr(SELECTED_RBF)
linear_folds, linear_ids, linear_truth, linear_oof = cv_svr(SELECTED_LINEAR)
assert np.array_equal(svr_ids, linear_ids)
display(pd.DataFrame({"model": ["RBF SVR", "Linear SVR"], "mean_fold_rmse": [rbf_folds.rmse.mean(), linear_folds.rmse.mean()], "sd_fold_rmse": [rbf_folds.rmse.std(ddof=1), linear_folds.rmse.std(ddof=1)]}))
'''),
        md("## Selected MLP CV, all five seeds [CV OOF]"),
        code(r'''
mlp_fold_rows = []
mlp_oof_by_seed = []
for seed in NEURAL_SEEDS:
    seed_preds = np.full(len(pool_ids), np.nan)
    fold_scores = []
    for fold_i in range(len(splits["folds"])):
        f = fold_features(df, splits, fold_i, order_mode="natural")
        model = fit_mlp(f["train"], hidden=SELECTED_MLP["hidden"], dropout=SELECTED_MLP["dropout"],
                        lr=SELECTED_MLP["lr"], weight_decay=SELECTED_MLP["weight_decay"],
                        batch_size=SELECTED_MLP["batch_size"], epochs=SELECTED_MLP["epochs"], seed=seed)
        pred = predict_mlp(model, f["val"])
        positions = np.searchsorted(pool_ids, f["val_ids"])
        seed_preds[positions] = pred
        metrics = score(f["val"]["y"], pred)
        fold_scores.append(metrics)
        mlp_fold_rows.append({"seed": seed, "fold": fold_i + 1, **metrics})
    assert np.isfinite(seed_preds).all()
    mlp_oof_by_seed.append(seed_preds)
mlp_oof_by_seed = np.asarray(mlp_oof_by_seed)
mlp_fold_table = pd.DataFrame(mlp_fold_rows)
display(mlp_fold_table.groupby("seed").agg({"rmse": ["mean", "std"], "mae": "mean", "r2": "mean"}))
'''),
        md("## OOF comparison and paired bootstrap [CV OOF]"),
        code(r'''
pool_truth = rows_by_id(df, pool_ids)[TARGET].to_numpy(dtype=np.float64)
def paired_bootstrap_rmse_diff(y, pred_a, pred_b, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        differences[i] = np.sqrt(np.mean((y[idx] - pred_a[idx]) ** 2)) - np.sqrt(np.mean((y[idx] - pred_b[idx]) ** 2))
    return {"diff": score(y, pred_a)["rmse"] - score(y, pred_b)["rmse"],
            "lo": float(np.quantile(differences, .025)), "hi": float(np.quantile(differences, .975))}

baseline_fold_rows = []
baseline_oof = np.full(len(pool_ids), np.nan)
for fold_i, fold in enumerate(splits["folds"]):
    fold_train = rows_by_id(df, fold["train_idx"])
    fold_validation = rows_by_id(df, fold["val_idx"])
    fold_mean = float(fold_train[TARGET].mean())
    baseline_prediction = np.full(len(fold_validation), fold_mean)
    baseline_oof[np.searchsorted(pool_ids, fold["val_idx"])] = baseline_prediction
    baseline_fold_rows.append({
        "fold": fold_i + 1,
        **score(fold_validation[TARGET].to_numpy(), baseline_prediction),
    })
assert np.isfinite(baseline_oof).all()
baseline_fold_table = pd.DataFrame(baseline_fold_rows)
print("[CV OOF] Per-fold training-mean baseline metrics:")
display(baseline_fold_table)
oof_rows = [{"model": "Per-fold training-mean baseline", **score(pool_truth, baseline_oof)},
            {"model": "RBF SVR", **score(svr_truth, rbf_oof)},
            {"model": "Linear SVR", **score(linear_truth, linear_oof)}]
for seed_i, seed in enumerate(NEURAL_SEEDS):
    oof_rows.append({"model": f"MLP seed {seed}", **score(pool_truth, mlp_oof_by_seed[seed_i])})
oof_table = pd.DataFrame(oof_rows)
display(oof_table)
bootstrap_by_seed = pd.DataFrame([
    {"seed": seed, **paired_bootstrap_rmse_diff(pool_truth, rbf_oof, mlp_oof_by_seed[i], seed=SEED + i)}
    for i, seed in enumerate(NEURAL_SEEDS)
])
bootstrap_by_seed["excludes_zero"] = (bootstrap_by_seed["lo"] > 0) | (bootstrap_by_seed["hi"] < 0)
display(bootstrap_by_seed)
print(f"Per-seed paired intervals excluding zero: {bootstrap_by_seed.excludes_zero.sum()}/{len(bootstrap_by_seed)} [CV OOF]")
mlp_seed_cv_rmse = mlp_fold_table.groupby("seed")["rmse"].mean().reindex(NEURAL_SEEDS)
baseline_cv_rmse = float(baseline_fold_table["rmse"].mean())
rbf_cv_rmse = float(rbf_folds["rmse"].mean())
fold_mean_summary = pd.DataFrame([
    {"model": "Per-fold training-mean baseline",
     "fold_mean_rmse": baseline_fold_table["rmse"].mean(),
     "sd_across_folds": baseline_fold_table["rmse"].std(ddof=1)},
    {"model": "RBF SVR",
     "fold_mean_rmse": rbf_folds["rmse"].mean(),
     "sd_across_folds": rbf_folds["rmse"].std(ddof=1)},
    {"model": "Linear SVR",
     "fold_mean_rmse": linear_folds["rmse"].mean(),
     "sd_across_folds": linear_folds["rmse"].std(ddof=1)},
    {"model": "MLP (mean across five seeds)",
     "fold_mean_rmse": mlp_seed_cv_rmse.mean(),
     "sd_across_folds": mlp_fold_table.groupby("seed")["rmse"].std(ddof=1).mean()},
])
print("[CV OOF] Fold-mean RMSE and SD across folds:")
display(fold_mean_summary)
cv_rbf_lower_rmse_seeds = mlp_seed_cv_rmse[mlp_seed_cv_rmse > rbf_cv_rmse].index.astype(int).tolist()
cv_rbf_favored_seeds = bootstrap_by_seed.loc[bootstrap_by_seed["hi"] < 0, "seed"].astype(int).tolist()
cv_mlp_favored_seeds = bootstrap_by_seed.loc[bootstrap_by_seed["lo"] > 0, "seed"].astype(int).tolist()
print(
    f"CV point RMSE is lower for RBF SVR than for {len(cv_rbf_lower_rmse_seeds)} of "
    f"{len(NEURAL_SEEDS)} MLP seeds ({cv_rbf_lower_rmse_seeds}); paired bootstrap 95% CIs "
    f"exclude zero in RBF's favor for {len(cv_rbf_favored_seeds)} seeds "
    f"({cv_rbf_favored_seeds}) and in MLP's favor for {len(cv_mlp_favored_seeds)} "
    f"({cv_mlp_favored_seeds})."
)
fig, ax = plt.subplots(figsize=(7, 4))
ax.axvline(baseline_cv_rmse, color="black", linewidth=1.5, label="Per-fold training-mean baseline")
ax.axvline(float(rbf_folds["rmse"].mean()), color="tab:orange", linestyle="--", label="RBF SVR")
ax.axvline(float(linear_folds["rmse"].mean()), color="tab:green", linestyle=":", label="Linear SVR")
ax.scatter(mlp_seed_cv_rmse.to_numpy(), NEURAL_SEEDS, color="tab:blue", label="MLP seed")
ax.set_xlim(0.2472, 0.2488)
ax.set_yticks(NEURAL_SEEDS)
ax.ticklabel_format(axis="x", style="plain", useOffset=False)
ax.set(title="Per-seed CV RMSE [CV OOF]", xlabel="Mean fold RMSE", ylabel="MLP seed")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.15, 1, 1)); fig.savefig(FIGURE_DIR / "cv_rmse_dotplot.png", dpi=300); plt.show()
fig, ax = plt.subplots(figsize=(7, 4))
ax.axvline(0, color="black", linewidth=1)
for row in bootstrap_by_seed.itertuples():
    ax.errorbar(row.diff, row.seed, xerr=[[row.diff-row.lo], [row.hi-row.diff]], fmt="o", color="tab:blue")
ax.set_yticks(range(5))
ax.set(title="RBF SVR minus MLP RMSE [CV OOF]", xlabel="Paired RMSE difference", ylabel="MLP seed")
fig.tight_layout(); fig.savefig(FIGURE_DIR / "oof_bootstrap.png", dpi=300); plt.show()
'''),
        md("## Tuning protocol"),
        code((r'''
from io import StringIO

recorded_sweep_csvs = __EMBEDDED_SWEEP_CSVS__
embedded_mlp_curve_png = __EMBEDDED_MLP_CURVE_PNG__
recorded_sweeps = [
    ("SVR sweep", "svr_cv_results.csv"),
    ("MLP architecture sweep", "mlp_arch_cv_results.csv"),
    ("MLP learning-rate sweep", "mlp_lr_cv_results.csv"),
    ("MLP weight-decay sweep", "mlp_wd_cv_results.csv"),
]
for label, filename in recorded_sweeps:
    print(f"{label} (`results/{filename}`):")
    display(pd.read_csv(StringIO(recorded_sweep_csvs[filename])))

if MODE == "FULL":
    print("FULL mode: rerunning SVR and staged MLP selection sweeps on pool folds only.")
    svr_candidates = [
        {"kernel": "rbf", "C": c, "epsilon": eps, "gamma": gamma}
        for c in [0.1, 0.31622776601683794, 1.0]
        for eps in [0.00375, 0.0075, 0.015]
        for gamma in [0.00003, 0.0001, 0.0003]
    ]
    svr_sweep_rows = []
    for params in svr_candidates:
        folds, _, _, _ = cv_svr(params)
        svr_sweep_rows.append({"params": params, "mean_rmse": folds.rmse.mean(), "sd_rmse": folds.rmse.std(ddof=1)})
    svr_sweep = pd.DataFrame(svr_sweep_rows).sort_values("mean_rmse")
    display(svr_sweep.head(10))

    def mlp_cv_config(hidden, dropout, lr, weight_decay, epochs=100):
        fold_rmse = []
        for fold_i in range(len(splits["folds"])):
            f = fold_features(df, splits, fold_i, order_mode="natural")
            model = fit_mlp(f["train"], hidden=hidden, dropout=dropout, lr=lr,
                            weight_decay=weight_decay, batch_size=64, epochs=epochs, seed=0)
            fold_rmse.append(score(f["val"]["y"], predict_mlp(model, f["val"]))["rmse"])
        return {"mean_rmse": float(np.mean(fold_rmse)), "sd_rmse": float(np.std(fold_rmse, ddof=1))}

    learning_rate_rows = []
    for lr in [3e-4, 1e-4, 3e-5]:
        learning_rate_rows.append({"lr": lr, **mlp_cv_config((64, 64, 32), .7, lr, 1e-4)})
    print("MLP learning-rate sweep [CV OOF]:")
    display(pd.DataFrame(learning_rate_rows).sort_values("mean_rmse"))

    architecture_rows = []
    for hidden, dropout in [((64, 32), .3), ((64, 64, 32), .5), ((64, 64, 32), .7), ((128, 64), .5)]:
        architecture_rows.append({"hidden": hidden, "dropout": dropout,
                                  **mlp_cv_config(hidden, dropout, 1e-4, 1e-4)})
    print("MLP architecture and dropout sweep [CV OOF]:")
    display(pd.DataFrame(architecture_rows).sort_values("mean_rmse"))

    weight_decay_rows = []
    for weight_decay in [1e-5, 1e-4, 1e-3]:
        weight_decay_rows.append({"weight_decay": weight_decay,
                                  **mlp_cv_config((64, 64, 32), .7, 1e-4, weight_decay)})
    print("MLP weight-decay sweep [CV OOF]:")
    display(pd.DataFrame(weight_decay_rows).sort_values("mean_rmse"))

    epoch_curves = []
    for fold_i in range(len(splits["folds"])):
        f = fold_features(df, splits, fold_i, order_mode="natural")
        seed_everything(0)
        net = MLP(f["train"]["X_all"].shape[1], hidden=(64, 64, 32), dropout=.7).to(DEVICE)
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
        x_train = torch.as_tensor(f["train"]["X_all"], dtype=torch.float32)
        y_train = torch.as_tensor(f["train"]["y"], dtype=torch.float32)
        x_val = torch.as_tensor(f["val"]["X_all"], dtype=torch.float32).to(DEVICE)
        y_val = f["val"]["y"]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0)
        for epoch in range(150):
            net.train()
            order = torch.randperm(len(y_train), generator=generator)
            for start in range(0, len(y_train), 64):
                batch = order[start:start + 64]
                optimizer.zero_grad(set_to_none=True)
                prediction = net(x_train[batch].to(DEVICE))
                loss = torch.nn.functional.mse_loss(prediction, y_train[batch].to(DEVICE))
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                val_prediction = net(x_val).detach().cpu().numpy()
            epoch_curves.append({"fold": fold_i + 1, "epoch": epoch + 1,
                                 "val_rmse": float(np.sqrt(np.mean((y_val - val_prediction) ** 2)))})
    epoch_curve = pd.DataFrame(epoch_curves)
    epoch_summary = epoch_curve.groupby("epoch")["val_rmse"].mean()
    selected_epoch = int(epoch_summary.rolling(5, min_periods=1, center=True).mean().idxmin())
    print(f"Selected MLP epoch by smoothed validation RMSE [CV OOF]: {selected_epoch}")
    plt.figure(figsize=(7, 4))
    plt.plot(epoch_summary.index, epoch_summary.values)
    plt.axvline(selected_epoch, color="red", linestyle="--")
    plt.xlabel("Epoch"); plt.ylabel("Mean validation RMSE"); plt.title("MLP learning curve [CV OOF]")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "mlp_learning_curve.png", dpi=300); plt.show()
else:
    print("FAST mode uses the frozen settings above; recorded sweep tables are displayed for reference.")
    from io import BytesIO

    mlp_curve_png = bytes.fromhex(embedded_mlp_curve_png)
    if not mlp_curve_png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The embedded MLP learning curve is not a PNG image.")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(plt.imread(BytesIO(mlp_curve_png)))
    ax.axis("off")
    ax.set_title("MLP learning curve [CV OOF]")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "mlp_learning_curve.png", dpi=300)
    plt.show()
''').replace("__EMBEDDED_SWEEP_CSVS__", repr(embedded_sweep_csvs))
            .replace("__EMBEDDED_MLP_CURVE_PNG__", repr(embedded_curve_png))),
        md("## MLP selection and CV reference checks"),
        code(r'''
mlp_selection = {
    "selection_basis": "pool-only CV sweep results",
    "selected_config": SELECTED_MLP,
    "mean_fold_cv_rmse": float(mlp_fold_table.rmse.mean()),
    "seed_rmse_sd": float(mlp_fold_table.groupby("seed").rmse.mean().std(ddof=1)),
}
display(pd.DataFrame([{
    "selection_basis": mlp_selection["selection_basis"],
    "selected_config": str(mlp_selection["selected_config"]),
    "mean_fold_cv_rmse": mlp_selection["mean_fold_cv_rmse"],
    "seed_rmse_sd": mlp_selection["seed_rmse_sd"],
}]))

# Frozen CV references retained from the repository's full pool-only run.
reference = {
    "RBF SVR CV RMSE": 0.24737956079855955,
    "MLP CV RMSE": 0.24763264759124315,
    "MLP seed SD": 0.00017703209311098573,
}
actual = {
    "RBF SVR CV RMSE": float(rbf_folds.rmse.mean()),
    "MLP CV RMSE": float(mlp_fold_table.rmse.mean()),
    "MLP seed SD": float(mlp_fold_table.groupby("seed").rmse.mean().std(ddof=1)),
}
verification = pd.DataFrame([
    {"quantity": name, "this_run": actual[name], "reference_full_run": value, "tolerance": 1e-6,
     "result": "PASS" if abs(actual[name] - value) <= 1e-6 else "FAIL"}
    for name, value in reference.items()
])
display(verification)
mlp_seed_cv = mlp_fold_table.groupby("seed")[["rmse", "mae", "r2"]].mean()
def cv_summary(frame):
    return {
        **{f"{metric}_mean": float(frame[metric].mean()) for metric in ("rmse", "mae", "r2")},
        **{f"{metric}_fold_sd": float(frame[metric].std(ddof=1)) for metric in ("rmse", "mae", "r2")},
    }
cv_summary_rows = {
    "Per-fold training-mean baseline": cv_summary(baseline_fold_table),
    "RBF SVR": cv_summary(rbf_folds),
    "Linear SVR": cv_summary(linear_folds),
    "MLP": {
        **{f"{metric}_mean": float(mlp_seed_cv[metric].mean()) for metric in ("rmse", "mae", "r2")},
        **{
            f"{metric}_fold_sd": float(mlp_fold_table.groupby("seed")[metric].std(ddof=1).mean())
            for metric in ("rmse", "mae", "r2")
        },
        **{f"{metric}_seed_sd": float(mlp_seed_cv[metric].std(ddof=1)) for metric in ("rmse", "mae", "r2")},
    },
}
report_numbers = {
    "oof_comparison": oof_rows,
    "bootstrap": bootstrap_by_seed.to_dict(orient="records"),
    "mlp_selection": mlp_selection,
}
report_numbers["cv_fold_summary"] = cv_summary_rows
write_report_numbers("notebook_02", {
    "model_settings": {
        "split_label": "frozen configuration",
        "values": {"RBF SVR": SELECTED_RBF, "Linear SVR": SELECTED_LINEAR, "MLP": SELECTED_MLP},
    },
    "cross_validation": {"split_label": "CV OOF, five pool folds and five MLP seeds", "values": report_numbers},
}, 15)
print(f"Notebook 02 elapsed seconds: {time.perf_counter() - STARTED_AT:.2f}")
'''),
    ]
    save_notebook("02_models_and_cv_tuning.ipynb", cells)


def notebook_03():
    cells = [
        md("""
# 03 — Frozen Final Evaluation

**Purpose:** fit the frozen RBF SVR, linear SVR, and selected MLP configuration on the 80% pool, then evaluate them on the held-out 600-row test set.
**Owner:** Hussain (metrics and final evaluation), with the model team.  
**How to run:** from the repository root, install `requirements_notebooks.txt`, place the CSV in `data/raw/` (or beside the notebook), leave `MODE=FAST` (default) or set `MODE=FULL` to rerun reduced tuning in notebook 02, then run notebooks 01, 02, and 03 in that order. This notebook takes about 1.5 minutes. **The test rows are accessed and scored only after the explicit unlock cell.**

The test set was scored in the main run and re-scored in notebook 03; it was never used for model or hyperparameter selection. Hyperparameters remain frozen. The dataset is simulated; these results do not establish real-world automation risk.
"""),
        code(setup_for_runtime(90, 90)),
        code(DATA_CODE),
        code(MLP_CODE),
        md("## Metric functions and unit tests"),
        code(r'''
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))

def r2(y_true, y_pred):
    return float(r2_score(y_true, y_pred))

def evaluate_all(y_true, y_pred):
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "r2": r2(y_true, y_pred)}

def mean_predictor_baseline(y_train, y_eval):
    return evaluate_all(y_eval, np.full(len(y_eval), np.mean(y_train)))

def bootstrap_rmse_diff_ci(y_true, pred_a, pred_b, n_boot=2000, alpha=.05, seed=SEED):
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        diffs[b] = rmse(y_true[index], pred_a[index]) - rmse(y_true[index], pred_b[index])
    return {"diff": rmse(y_true, pred_a) - rmse(y_true, pred_b),
            "lo": float(np.quantile(diffs, alpha / 2)),
            "hi": float(np.quantile(diffs, 1 - alpha / 2))}

tiny_y = np.array([.2, .4, .6])
tiny_pred = np.array([.3, .4, .5])
assert abs(rmse(tiny_y, tiny_pred) - np.sqrt(2 / 300)) < 1e-12
assert abs(mae(tiny_y, tiny_pred) - 1 / 15) < 1e-12
assert abs(r2(tiny_y, tiny_pred) - .75) < 1e-12
assert evaluate_all(tiny_y, tiny_y)["r2"] == 1.0
assert mean_predictor_baseline(tiny_y, tiny_y)["rmse"] >= 0
print("Metric unit tests: PASS")
'''),
        md("## Frozen settings and final fit on the pool [POOL, diagnostic]"),
        code(r'''
FROZEN = {
    "manifest_commit": "acc4d3d44b8304522fe406e7f6d2d542337ca0c3",
    "split_fingerprint": "ac599db668cc",
    "rbf_svr": {"kernel": "rbf", "C": 0.31622776601683794, "epsilon": 0.0075, "gamma": 0.0001},
    "linear_svr": {"kernel": "linear", "C": 0.1, "epsilon": 0.1},
    "mlp": {"lr": 1e-4, "weight_decay": 1e-4, "batch_size": 64, "epochs": 458,
            "hidden": (64, 64, 32), "dropout": 0.7},
}
assert FROZEN["split_fingerprint"] == splits["fingerprint"]
display(pd.DataFrame([
    {"model": "RBF SVR", **FROZEN["rbf_svr"]},
    {"model": "Linear SVR", **FROZEN["linear_svr"]},
    {"model": "MLP", **{k: str(v) for k, v in FROZEN["mlp"].items()}},
]))
training_pool = rows_by_id(df, pool_ids)
torch.set_num_threads(1)
fixed_feature_order = compute_skill_order(training_pool)
print("Fixed feature column order from the training pool:", fixed_feature_order)
final_preprocessor = Preprocessor(fixed_feature_order).fit(training_pool)
pool_features = final_preprocessor.transform(training_pool)
frozen_rbf = SVR(**FROZEN["rbf_svr"]).fit(pool_features["X_all"], pool_features["y"])
frozen_linear = SVR(**FROZEN["linear_svr"]).fit(pool_features["X_all"], pool_features["y"])
frozen_mlp_models = [
    fit_mlp(pool_features, hidden=FROZEN["mlp"]["hidden"], dropout=FROZEN["mlp"]["dropout"],
            lr=FROZEN["mlp"]["lr"], weight_decay=FROZEN["mlp"]["weight_decay"],
            batch_size=FROZEN["mlp"]["batch_size"], epochs=FROZEN["mlp"]["epochs"], seed=seed)
    for seed in NEURAL_SEEDS
]
training_mean = float(pool_features["y"].mean())
print(f"Pool fitting complete: {len(training_pool)} rows; training mean={training_mean:.6f}.")
'''),
        md("## Guarded test access — do not run out of order"),
        code(r'''
class TestGuard:
    def __init__(self, full_frame, test_row_ids):
        self._full_frame = full_frame
        self._test_row_ids = np.asarray(test_row_ids)
        self._unlocked = False

    def unlock(self):
        self._unlocked = True

    def access(self):
        if not self._unlocked:
            raise RuntimeError("Test rows are locked until the explicit unlock cell.")
        return rows_by_id(self._full_frame, self._test_row_ids)

test_guard = TestGuard(df, splits["test_idx"])
try:
    test_guard.access()
    raise AssertionError("Guard failed to lock test rows.")
except RuntimeError:
    print("TestGuard pre-unlock check: PASS")
'''),
        md("""
## FINAL TEST EVALUATION — frozen models on the held-out set

The following cell is the explicit unlock. The test set was scored in the main run and re-scored in notebook 03; it was never used for model or hyperparameter selection. This cell only evaluates the frozen models.
"""),
        code(r'''
UNLOCK_TEST = True
assert UNLOCK_TEST is True
test_guard.unlock()
test_rows = test_guard.access()
test_features = final_preprocessor.transform(test_rows)
y_test = test_features["y"].astype(np.float64)
pred_rbf = frozen_rbf.predict(test_features["X_all"])
pred_linear = frozen_linear.predict(test_features["X_all"])
pred_mlp = np.vstack([predict_mlp(model, test_features) for model in frozen_mlp_models])
assert pred_mlp.shape == (5, len(y_test))

test_metrics = [
    {"model": "Training-pool mean", **mean_predictor_baseline(pool_features["y"], y_test)},
    {"model": "RBF SVR", **evaluate_all(y_test, pred_rbf)},
    {"model": "Linear SVR", **evaluate_all(y_test, pred_linear)},
]
mlp_seed_metrics = pd.DataFrame([
    {"seed": seed, **evaluate_all(y_test, pred_mlp[i])}
    for i, seed in enumerate(NEURAL_SEEDS)
])
mlp_summary = {
    metric: (float(mlp_seed_metrics[metric].mean()), float(mlp_seed_metrics[metric].std(ddof=1)))
    for metric in ["rmse", "mae", "r2"]
}
test_metrics.append({"model": "MLP mean", **{k: v[0] for k, v in mlp_summary.items()}})
metrics_table = pd.DataFrame(test_metrics)
display(metrics_table)
display(mlp_seed_metrics)
print("MLP per-seed mean and sample SD:", mlp_summary)
test_baseline_rmse = float(metrics_table.loc[metrics_table.model == "Training-pool mean", "rmse"].iloc[0])
fig, ax = plt.subplots(figsize=(7, 4))
ax.axvline(test_baseline_rmse, color="black", linewidth=1.5, label="Training-pool mean baseline")
ax.axvline(float(metrics_table.loc[metrics_table.model == "RBF SVR", "rmse"].iloc[0]),
           color="tab:orange", linestyle="--", label="RBF SVR")
ax.axvline(float(metrics_table.loc[metrics_table.model == "Linear SVR", "rmse"].iloc[0]),
           color="tab:green", linestyle=":", label="Linear SVR")
ax.scatter(mlp_seed_metrics["rmse"], mlp_seed_metrics["seed"], color="tab:blue", label="MLP seed")
ax.set_xlim(0.2484, 0.2520)
ax.set_yticks(NEURAL_SEEDS)
ax.ticklabel_format(axis="x", style="plain", useOffset=False)
ax.set(title="Per-seed test RMSE [TEST]", xlabel="RMSE", ylabel="MLP seed")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.15, 1, 1)); fig.savefig(FIGURE_DIR / "test_rmse_dotplot.png", dpi=300); plt.show()
'''),
        md("        ## Paired final-test bootstrap [TEST]"),
        code(r'''
bootstrap_rows = []
for seed_i, seed in enumerate(NEURAL_SEEDS):
    result = bootstrap_rmse_diff_ci(y_test, pred_rbf, pred_mlp[seed_i], seed=SEED + seed)
    bootstrap_rows.append({"comparison": f"RBF SVR minus MLP seed {seed}", "seed": seed, **result})
bootstrap_table = pd.DataFrame(bootstrap_rows)
bootstrap_table["excludes_zero"] = (bootstrap_table["lo"] > 0) | (bootstrap_table["hi"] < 0)
display(bootstrap_table)
print(f"SVR vs MLP intervals excluding zero: {bootstrap_table.excludes_zero.sum()}/{len(bootstrap_table)}")
test_rbf_favored_seeds = bootstrap_table.loc[bootstrap_table["hi"] < 0, "seed"].astype(int).tolist()
test_mlp_favored_seeds = bootstrap_table.loc[bootstrap_table["lo"] > 0, "seed"].astype(int).tolist()
print(
    f"Final-test paired bootstrap 95% CIs exclude zero in RBF's favor for "
    f"{len(test_rbf_favored_seeds)} of {len(NEURAL_SEEDS)} seeds ({test_rbf_favored_seeds}) "
    f"and in MLP's favor for {len(test_mlp_favored_seeds)} "
    f"({test_mlp_favored_seeds})."
)
fig, ax = plt.subplots(figsize=(7, 4))
ax.axvline(0, color="black", linewidth=1)
for row in bootstrap_table.itertuples():
    ax.errorbar(row.diff, row.seed, xerr=[[row.diff-row.lo], [row.hi-row.diff]], fmt="o")
ax.set_yticks(range(5))
ax.set(title="Paired bootstrap: RBF SVR minus MLP [TEST]", xlabel="RMSE difference", ylabel="MLP seed")
fig.tight_layout(); fig.savefig(FIGURE_DIR / "final_test_bootstrap.png", dpi=300); plt.show()
'''),
        md("""
**Seed-level paired-bootstrap summary [CV OOF and TEST]:** the CV interval favors RBF SVR over the MLP for seed 3 only (1 of 5 seeds); on the held-out test set, no seed's interval excludes zero. This describes paired-bootstrap uncertainty, not point-RMSE wins.
"""),
        md("## Residual analysis [TEST] and leakage-free check [CV OOF]"),
        code(r'''
print("[TEST] Residuals are post-hoc diagnostics only and were not used for model selection.")
test_residual = y_test - pred_rbf
prediction_summary = {"minimum": float(pred_rbf.min()), "maximum": float(pred_rbf.max()), "sd": float(pred_rbf.std(ddof=1))}
print("RBF prediction range and spread [TEST]:", prediction_summary)
test_analysis = test_rows.copy()
test_analysis["actual"] = y_test
test_analysis["predicted"] = pred_rbf
test_analysis["residual"] = test_residual
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes[0, 0].scatter(pred_rbf, test_residual, alpha=.5); axes[0, 0].axhline(0, color="red"); axes[0, 0].set(title="Residual vs predicted [TEST]", xlabel="Prediction", ylabel="Actual - predicted")
axes[0, 1].hist(test_residual, bins=25, edgecolor="black"); axes[0, 1].set(title="Residual distribution [TEST]", xlabel="Residual", ylabel="Rows")
stats.probplot(test_residual, dist="norm", plot=axes[1, 0]); axes[1, 0].set_title("Residual QQ plot [TEST]")
axes[1, 1].scatter(y_test, pred_rbf, alpha=.5); axes[1, 1].plot([0, 1], [0, 1], "r--"); axes[1, 1].set(title="Actual vs predicted [TEST]", xlabel="Actual", ylabel="Prediction")
fig.tight_layout(); fig.savefig(FIGURE_DIR / "test_residual_analysis.png", dpi=300); plt.show()

error_by_risk = test_analysis.groupby(RISK)["residual"].agg(["mean", "std", "count"])
display(error_by_risk)
test_analysis["salary_quartile"] = pd.qcut(test_analysis["Average_Salary"], q=4, duplicates="drop")
error_by_salary = test_analysis.groupby("salary_quartile", observed=True).agg(
    mean_residual=("residual", "mean"), rmse=("residual", lambda x: float(np.sqrt(np.mean(x**2)))), count=("residual", "size"))
display(error_by_salary)
high_threshold = test_analysis["actual"].quantile(.75)
high_risk_rmse = rmse(test_analysis.loc[test_analysis["actual"] >= high_threshold, "actual"],
                      test_analysis.loc[test_analysis["actual"] >= high_threshold, "predicted"])
print(f"High-risk quartile RMSE [TEST]: {high_risk_rmse:.6f}")
worst = test_analysis.assign(absolute_error=lambda x: x.residual.abs()).nlargest(10, "absolute_error")[
    [JOB_TITLE, "actual", "predicted", "residual", "absolute_error"]
]
display(worst)
print("Risk-category residuals reflect predictions near 0.5 for nearly all rows; the category means mirror the target ranges.")

oof_rows, oof_pred = [], np.full(len(pool_ids), np.nan)
for fold_i in range(len(splits["folds"])):
    f = fold_features(df, splits, fold_i, order_mode="clustered")
    model = SVR(**FROZEN["rbf_svr"]).fit(f["train"]["X_all"], f["train"]["y"])
    pred = model.predict(f["val"]["X_all"])
    oof_pred[np.searchsorted(pool_ids, f["val_ids"])] = pred
assert np.isfinite(oof_pred).all()
oof_truth = rows_by_id(df, pool_ids)[TARGET].to_numpy(dtype=np.float64)
oof_residual = oof_truth - oof_pred
print(f"[CV OOF] RBF residual range={oof_residual.min():.6f} to {oof_residual.max():.6f}; RMSE={rmse(oof_truth, oof_pred):.6f}")
'''),
        md("""
The table of largest test errors is used for description only; no model or hyperparameter was changed because of it.
"""),
        md("## Reference comparison, computed conclusion, and report numbers"),
        code(r'''
# Reference values copied from artifacts/hussain/final_test/final_test_results.csv.
reference_test = {
    "Training-pool mean": {"rmse": .24882385628860698, "mae": .21269833333333332, "r2": -.00005780032639735033},
    "RBF SVR": {"rmse": .24986323620918824, "mae": .21346867128214678, "r2": -.008430075976982643},
    "Linear SVR": {"rmse": .25164380102340544, "mae": .21451615215080655, "r2": -.022853749614492047},
    "MLP mean": {"rmse": .2500947389761051, "mae": .21384117850740753, "r2": -.010299787486800493},
}
verification_rows = []
for row in metrics_table.to_dict(orient="records"):
    for metric in ["rmse", "mae", "r2"]:
        expected = reference_test[row["model"]][metric]
        actual = row[metric]
        verification_rows.append({"model": row["model"], "metric": metric, "this_run": actual,
                                  "reference_full_run": expected, "tolerance": 1e-6,
                                  "result": "PASS" if abs(actual - expected) <= 1e-6 else "FAIL"})
test_verification = pd.DataFrame(verification_rows)
display(test_verification)
below_baseline = metrics_table[metrics_table.model != "Training-pool mean"].rmse.min() < metrics_table.loc[metrics_table.model == "Training-pool mean", "rmse"].iloc[0]
any_positive_r2 = bool((metrics_table[metrics_table.model != "Training-pool mean"].r2 > 0).any())
test_rbf_favored_seeds = bootstrap_table.loc[bootstrap_table["hi"] < 0, "seed"].astype(int).tolist()
test_mlp_favored_seeds = bootstrap_table.loc[bootstrap_table["lo"] > 0, "seed"].astype(int).tolist()
conclusion = (
    f"Across {len(test_rows)} held-out rows, any model RMSE below the training-mean baseline: {below_baseline}; "
    f"any model R-squared positive: {any_positive_r2}. "
    f"Final-test paired bootstrap 95% CIs exclude zero in RBF's favor for {len(test_rbf_favored_seeds)} "
    f"of {len(bootstrap_table)} seeds ({test_rbf_favored_seeds}) and in MLP's favor for "
    f"{len(test_mlp_favored_seeds)} ({test_mlp_favored_seeds}). "
    + ("The frozen models show negligible signal beyond the training-mean baseline." if not below_baseline and not any_positive_r2 else "Interpret differences alongside the simulated-data limitation.")
)
display(Markdown("**Computed conclusion [TEST]:** " + conclusion))
report_numbers = {
    "dataset": {"rows": len(df), "pool_rows": len(pool), "test_rows": len(test_rows), "fingerprint": splits["fingerprint"], "split_label": "[TEST, 600 rows; scored in main run and re-scored in notebook 03; never used for model or hyperparameter selection]"},
    "final_test_metrics": metrics_table.to_dict(orient="records"),
    "mlp_seed_metrics": mlp_seed_metrics.to_dict(orient="records"),
    "bootstrap": bootstrap_table.to_dict(orient="records"),
    "prediction_summary": prediction_summary,
    "conclusion": conclusion,
}
write_report_numbers("notebook_03", {
    "final_evaluation": {
        "split_label": "TEST, 600 rows; scored in main run and re-scored in notebook 03; never used for model or hyperparameter selection",
        "values": report_numbers,
    },
    "selected_models": {
        "split_label": "frozen settings",
        "values": FROZEN,
    },
}, 19)
print("Final test reference check:", "PASS" if test_verification.result.eq("PASS").all() else "FAIL (differences reported above)")
print(f"Notebook 03 elapsed seconds: {time.perf_counter() - STARTED_AT:.2f}")
'''),
    ]
    save_notebook("03_final_evaluation.ipynb", cells)


if __name__ == "__main__":
    notebook_01()
    notebook_02()
    notebook_03()
    print("Generated submission notebooks in", OUT)
