from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.svm import SVR

from piano.config import SEED
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order, shuffled_skill_order

DEFAULT_C = 1.0
DEFAULT_EPSILON = 0.05
C_GRID = (0.001, 0.01, 0.1, 1.0)
EPSILON_GRID = (0.01, 0.05, 0.1)


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def fit_linear_svr(
    train_df: pd.DataFrame,
    C: float = DEFAULT_C,
    epsilon: float = DEFAULT_EPSILON,
    include_job_title: bool = False,
):
    prep = Preprocessor(include_job_title=include_job_title).fit(train_df)
    feats = prep.transform(train_df)
    model = SVR(kernel="linear", C=C, epsilon=epsilon).fit(feats.X_all, feats.y)
    return prep, model


def linear_svr_coefficients(
    train_df: pd.DataFrame,
    C: float = DEFAULT_C,
    epsilon: float = DEFAULT_EPSILON,
    include_job_title: bool = False,
) -> pd.DataFrame:
    prep, model = fit_linear_svr(train_df, C=C, epsilon=epsilon, include_job_title=include_job_title)
    names = prep.transform(train_df.iloc[:1]).feature_names
    coef = np.asarray(model.coef_).ravel()
    out = pd.DataFrame({"feature": names, "coefficient": coef})
    order = np.argsort(-np.abs(out["coefficient"].to_numpy()), kind="stable")
    return out.iloc[order].reset_index(drop=True)


def tune_linear_svr(
    df: pd.DataFrame,
    splits,
    C_grid=C_GRID,
    epsilon_grid=EPSILON_GRID,
    include_job_title: bool = False,
) -> pd.DataFrame:
    from piano.daniel.data import rows

    fold_data = []
    for fold in splits.folds:
        tr, va = rows(df, fold.train_idx), rows(df, fold.val_idx)
        prep = Preprocessor(include_job_title=include_job_title).fit(tr)
        fold_data.append((prep.transform(tr), prep.transform(va)))

    results = []
    for C, eps in itertools.product(C_grid, epsilon_grid):
        scores = []
        for ftr, fva in fold_data:
            model = SVR(kernel="linear", C=C, epsilon=eps).fit(ftr.X_all, ftr.y)
            scores.append(_rmse(fva.y, model.predict(fva.X_all)))
        results.append({"C": C, "epsilon": eps, "cv_rmse_mean": np.mean(scores), "cv_rmse_std": np.std(scores)})
    return pd.DataFrame(results).sort_values("cv_rmse_mean").reset_index(drop=True)


def run_shuffled_control(
    train_eval_fn,
    n_shuffles: int = 5,
    seed: int = SEED,
    clustered_order: list[str] | None = None,
) -> pd.DataFrame:
    if clustered_order is None:
        from piano.daniel.data import load_clean, load_splits, make_splits, rows

        df = load_clean()
        try:
            splits = load_splits()
        except FileNotFoundError:
            splits = make_splits(df, seed=seed)
        clustered_order = compute_skill_order(rows(df, splits.train_pool_idx))

    records = [{"condition": "clustered", "seed": None, "order": ",".join(clustered_order),
                "score": float(train_eval_fn(list(clustered_order)))}]
    for i in range(n_shuffles):
        order = shuffled_skill_order(seed + i)
        records.append({"condition": "shuffled", "seed": seed + i, "order": ",".join(order),
                        "score": float(train_eval_fn(order))})

    result = pd.DataFrame(records)
    result["seed"] = result["seed"].astype("Int64")
    shuffled = result.loc[result["condition"] == "shuffled", "score"]
    clustered = result.loc[0, "score"]
    result.attrs["summary"] = {
        "clustered_score": float(clustered),
        "shuffled_mean": float(shuffled.mean()) if len(shuffled) else float("nan"),
        "shuffled_std": float(shuffled.std(ddof=1)) if len(shuffled) > 1 else float("nan"),
        "n_shuffles_beaten": int((clustered < shuffled).sum()),
        "n_shuffles": int(len(shuffled)),
    }
    return result
