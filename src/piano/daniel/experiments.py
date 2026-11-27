# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Linear-SVR coefficient and shuffled-order controls."""

import numpy as np
import pandas as pd
from sklearn.svm import SVR

from piano.config import COLS, SEED
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order, shuffled_skill_order


def linear_svr_coefficients(train_df) -> pd.DataFrame:
    """Fit standardized linear SVR and rank feature coefficients by magnitude."""
    order = compute_skill_order(train_df)
    features = Preprocessor(skill_order=order).fit(train_df).transform(train_df)
    model = SVR(kernel="linear", C=1.0, epsilon=0.1)
    model.fit(features.X_all, features.y)
    names = features.tab_names + features.skill_names
    result = pd.DataFrame({
        "feature": names,
        "coefficient": np.asarray(model.coef_[0], dtype=float),
    })
    return result.iloc[
        np.argsort(-np.abs(result["coefficient"].to_numpy()), kind="stable")
    ].reset_index(drop=True)


def run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED) -> pd.DataFrame:
    """Compare clustered skill order with shuffled permutations and summarize shuffles."""
    clustered_score = float(train_eval_fn(list(COLS["skills"])))
    rows = [{"order": "clustered", "score": clustered_score}]
    scores = []
    rng = np.random.default_rng(seed)
    for index in range(n_shuffles):
        permutation = list(COLS["skills"])
        rng.shuffle(permutation)
        score = float(train_eval_fn(permutation))
        scores.append(score)
        rows.append({"order": f"shuffled_{index + 1}", "score": score})
    rows.append({"order": "shuffled_mean", "score": float(np.mean(scores))})
    rows.append({
        "order": "shuffled_std",
        "score": float(np.std(scores, ddof=1) if len(scores) > 1 else 0.0),
    })
    return pd.DataFrame(rows)
