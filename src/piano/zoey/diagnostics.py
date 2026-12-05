# Pool-only diagnostics for the non-CNN submission work.
"""Leakage-safe diagnostics for data structure and model signal."""

from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.svm import SVR

from piano.config import ARTIFACT_DIR, COLS, EDUCATION_ORDER, SEED, TAB_FEATURES
from piano.daniel.preprocess import Preprocessor
from piano.zoey.data_access import fold_features, pool_df
from piano.zoey.mlp_net import MLPConfig, load_selected_mlp_config
from piano.zoey.train import fit_mlp, predict_mlp_model


def skill_correlation_summary(df_train):
    """Return Pearson/Spearman mean off-diagonal correlations and save a heatmap."""
    skills = df_train[COLS["skills"]]
    pearson = skills.corr(method="pearson").to_numpy()
    spearman = skills.corr(method="spearman").to_numpy()
    mask = ~np.eye(len(COLS["skills"]), dtype=bool)
    pearson_mean = float(np.abs(pearson[mask]).mean())
    spearman_mean = float(np.abs(spearman[mask]).mean())

    (ARTIFACT_DIR / "zoey").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(skills.corr(method="pearson"), cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
    sns.heatmap(skills.corr(method="spearman"), cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[0].set_title("Pearson")
    axes[1].set_title("Spearman")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "zoey" / "skill_corr.png", dpi=150)
    plt.close(fig)
    print(f"Mean absolute skill correlation - Pearson: {pearson_mean:.6f}")
    print(f"Mean absolute skill correlation - Spearman: {spearman_mean:.6f}")
    return {"pearson": pearson_mean, "spearman": spearman_mean}


def target_structure(pool):
    """Return target quantiles and category counts/ranges."""
    target = pool[COLS["target"]].to_numpy(dtype=np.float64)
    quantiles = pool[COLS["target"]].quantile([0, .05, .25, .50, .75, .95, 1]).to_dict()
    category_summary = pool.groupby(COLS["risk_category"])[COLS["target"]].agg(
        ["count", "min", "max", "mean", "std"]
    )
    return target, quantiles, category_summary


def univariate_screen(pool, n_boot=2000):
    """Pearson/Spearman/MI screening with bootstrap correlation intervals."""
    features = TAB_FEATURES + COLS["skills"]
    y = pool[COLS["target"]].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(SEED)
    rows = []
    x_matrix = pool[features].copy()
    education_map = {level: i for i, level in enumerate(EDUCATION_ORDER)}
    x_matrix[COLS["education"]] = x_matrix[COLS["education"]].map(education_map)
    mi = mutual_info_regression(
        x_matrix.to_numpy(dtype=np.float64),
        y,
        random_state=SEED,
    )
    for feature, mi_value in zip(features, mi):
        if feature == COLS["education"]:
            x = x_matrix[feature].to_numpy(dtype=np.float64)
        else:
            x = pool[feature].to_numpy(dtype=np.float64)
        pearson = stats.pearsonr(x, y)
        spearman = stats.spearmanr(x, y)
        pearson_boot = np.empty(n_boot)
        spearman_boot = np.empty(n_boot)
        for i in range(n_boot):
            sample = rng.integers(0, len(y), len(y))
            pearson_boot[i] = np.corrcoef(x[sample], y[sample])[0, 1]
            spearman_boot[i] = stats.spearmanr(x[sample], y[sample]).statistic
        rows.append({
            "feature": feature,
            "pearson": pearson.statistic,
            "pearson_lo": np.quantile(pearson_boot, .025),
            "pearson_hi": np.quantile(pearson_boot, .975),
            "spearman": spearman.statistic,
            "spearman_lo": np.quantile(spearman_boot, .025),
            "spearman_hi": np.quantile(spearman_boot, .975),
            "mutual_information": mi_value,
        })
    return pd.DataFrame(rows)


def job_title_diagnostic(pool):
    """Return title means and ANOVA/eta-squared diagnostics."""
    y = pool[COLS["target"]].to_numpy(dtype=np.float64)
    title = pool[COLS["job_title"]].astype(str)
    title_summary = pool.groupby(COLS["job_title"], sort=False)[COLS["target"]].agg(
        ["count", "mean", "std"]
    ).sort_values("mean")
    overall_mean = y.mean()
    ss_between = sum(
        len(group) * (group[COLS["target"]].mean() - overall_mean) ** 2
        for _, group in pool.groupby(COLS["job_title"])
    )
    ss_total = float(np.sum((y - overall_mean) ** 2))
    eta_squared = ss_between / ss_total
    groups = [
        group[COLS["target"]].to_numpy(dtype=np.float64)
        for _, group in pool.groupby(COLS["job_title"])
    ]
    anova = stats.f_oneway(*groups)
    return title_summary, float(eta_squared), float(anova.statistic), float(anova.pvalue)


def _rbf_fold_rmses(df, splits, params):
    fold_rmse = []
    for fold_i in range(len(splits.folds)):
        fold = fold_features(df, splits, fold_i, order_mode="clustered")
        model = SVR(**params).fit(fold.train.X_all, fold.train.y)
        pred = model.predict(fold.val.X_all)
        fold_rmse.append(float(np.sqrt(np.mean((fold.val.y - pred) ** 2))))
    return np.asarray(fold_rmse)


def permutation_baseline_rbf(df, splits, params, n_permutations=50):
    """SVR label-permutation baseline with shuffled training targets."""
    real = _rbf_fold_rmses(df, splits, params)
    rng = np.random.default_rng(SEED)
    permuted = []
    for _ in range(n_permutations):
        fold_rmse = []
        for fold_i in range(len(splits.folds)):
            fold = fold_features(df, splits, fold_i, order_mode="clustered")
            permuted_train = replace(fold.train)
            permuted_train.y = rng.permutation(fold.train.y)
            model = SVR(**params).fit(permuted_train.X_all, permuted_train.y)
            pred = model.predict(fold.val.X_all)
            fold_rmse.append(float(np.sqrt(np.mean((fold.val.y - pred) ** 2))))
        permuted.append(float(np.mean(fold_rmse)))
    permuted = np.asarray(permuted)
    real_mean = float(real.mean())
    p_value = float(np.mean(permuted <= real_mean))
    return real_mean, permuted, p_value


def _mlp_fold_rmses(cfg, df, splits, permute=False, rng=None):
    fold_rmse = []
    for fold_i in range(len(splits.folds)):
        fold = fold_features(df, splits, fold_i, order_mode="natural")
        train_fs = fold.train
        if permute:
            train_fs = replace(train_fs)
            train_fs.y = rng.permutation(train_fs.y)
        model, _ = fit_mlp(cfg, train_fs, fold.val, seed=0, epochs=100, device="cpu")
        pred = predict_mlp_model(model, fold.val, device="cpu")
        fold_rmse.append(float(np.sqrt(np.mean((fold.val.y - pred) ** 2))))
    return np.asarray(fold_rmse)


def permutation_baseline_mlp(df, splits, n_permutations=10):
    """MLP label-permutation baseline with 100 epochs, seed 0."""
    selected = load_selected_mlp_config()
    cfg = MLPConfig(
        lr=selected.lr,
        weight_decay=selected.weight_decay,
        batch_size=selected.batch_size,
        epochs=100,
        hidden=selected.hidden,
        dropout=selected.dropout,
    )
    real = _mlp_fold_rmses(cfg, df, splits)
    rng = np.random.default_rng(SEED)
    permuted = np.asarray([
        float(_mlp_fold_rmses(cfg, df, splits, permute=True, rng=rng).mean())
        for _ in range(n_permutations)
    ])
    real_mean = float(real.mean())
    p_value = float(np.mean(permuted <= real_mean))
    return real_mean, permuted, p_value


def r2_vs_mean_fold(y_true, pred):
    mean = y_true.mean()
    ss_res = np.sum((y_true - pred) ** 2)
    ss_tot = np.sum((y_true - mean) ** 2)
    return float(1 - ss_res / ss_tot)


def flexible_cv(df, splits):
    """Random forest and gradient boosting CV on the same 15 features."""
    rows = []
    for name, constructor in (
        ("RandomForest", lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt",
            random_state=SEED, n_jobs=-1,
        )),
        ("GradientBoosting", lambda: GradientBoostingRegressor(
            n_estimators=150, learning_rate=.05, max_depth=2,
            random_state=SEED,
        )),
    ):
        fold_rmses, fold_r2 = [], []
        for fold_i in range(len(splits.folds)):
            fold = fold_features(df, splits, fold_i, order_mode="natural")
            model = constructor().fit(fold.train.X_all, fold.train.y)
            pred = model.predict(fold.val.X_all)
            fold_rmses.append(float(np.sqrt(np.mean((fold.val.y - pred) ** 2))))
            fold_r2.append(r2_vs_mean_fold(fold.val.y, pred))
        rows.append({
            "model": name,
            "cv_rmse": float(np.mean(fold_rmses)),
            "cv_r2": float(np.mean(fold_r2)),
            "rmse_sd": float(np.std(fold_rmses, ddof=1)),
        })
    return pd.DataFrame(rows)


def posthoc_title_cv(df, splits, rbf_params):
    """Post-hoc CV with Job_Title, explicitly exploratory and test-free."""
    rows = []
    models = (
        ("RBF_SVR_title", "svr"),
        ("RandomForest_title", "rf"),
        ("GradientBoosting_title", "gb"),
    )
    for name, kind in models:
        fold_rmses, fold_r2 = [], []
        for fold_i in range(len(splits.folds)):
            train_ids = splits.folds[fold_i].train_idx
            val_ids = splits.folds[fold_i].val_idx
            pre = Preprocessor(include_job_title=True).fit(
                df[df["row_id"].isin(train_ids)]
            )
            train = pre.transform(df[df["row_id"].isin(train_ids)])
            val = pre.transform(df[df["row_id"].isin(val_ids)])
            if kind == "svr":
                model = SVR(**rbf_params)
            elif kind == "rf":
                model = RandomForestRegressor(
                    n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                    random_state=SEED, n_jobs=-1,
                )
            else:
                model = GradientBoostingRegressor(
                    n_estimators=150, learning_rate=.05, max_depth=2,
                    random_state=SEED,
                )
            model.fit(train.X_all, train.y)
            pred = model.predict(val.X_all)
            fold_rmses.append(float(np.sqrt(np.mean((val.y - pred) ** 2))))
            fold_r2.append(r2_vs_mean_fold(val.y, pred))
        rows.append({
            "model": name,
            "cv_rmse": float(np.mean(fold_rmses)),
            "cv_r2": float(np.mean(fold_r2)),
            "rmse_sd": float(np.std(fold_rmses, ddof=1)),
        })
    return pd.DataFrame(rows)
