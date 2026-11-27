import numpy as np
import pandas as pd
import pytest

from piano.config import COLS, SEED, TAB_FEATURES
from piano.daniel.data import load_clean, load_splits, make_splits, rows
from piano.daniel.experiments import linear_svr_coefficients, run_shuffled_control
from piano.daniel.preprocess import Preprocessor
from piano.daniel.skill_order import compute_skill_order, shuffled_skill_order


def test_load_clean_contract():
    df = load_clean()
    df_again = load_clean()
    assert "row_id" in df.columns
    assert df["row_id"].dtype.kind in "iu"
    assert df["row_id"].nunique() == len(df)
    pd.testing.assert_frame_equal(
        df.sort_values("row_id").reset_index(drop=True),
        df_again.sort_values("row_id").reset_index(drop=True),
    )
    assert df[COLS["target"]].between(0, 1).all()
    feature_columns = TAB_FEATURES + COLS["skills"]
    assert not df[feature_columns + [COLS["target"]]].isna().any().any()


def test_splits_contract():
    df = load_clean()
    splits = make_splits(df)
    repeated = make_splits(df)
    assert len(splits.test_idx) == pytest.approx(len(df) * 0.20, abs=1)
    assert len(splits.folds) == 5
    assert splits.seed == SEED

    test_idx = set(splits.test_idx)
    pool = set(df["row_id"]) - test_idx
    all_train = set()
    all_val = set()
    for fold in splits.folds:
        train = set(fold.train_idx)
        val = set(fold.val_idx)
        assert test_idx.isdisjoint(train)
        assert test_idx.isdisjoint(val)
        assert train.isdisjoint(val)
        assert train | val == pool
        all_train.update(train)
        all_val.update(val)
    assert all_val == pool
    assert len(all_val) == len(pool)

    assert splits.fingerprint == repeated.fingerprint
    assert np.array_equal(
        np.sort(splits.test_idx),
        np.sort(repeated.test_idx),
    )

    full_risk = df[COLS["risk_category"]].value_counts(normalize=True)
    test_risk = rows(df, splits.test_idx)[COLS["risk_category"]].value_counts(normalize=True)
    assert (test_risk - full_risk).abs().max() <= 0.03
    for fold in splits.folds:
        val_risk = rows(df, fold.val_idx)[COLS["risk_category"]].value_counts(normalize=True)
        assert (val_risk - full_risk).abs().max() <= 0.03

    round_trip = load_splits()
    assert round_trip.fingerprint == splits.fingerprint
    assert np.array_equal(round_trip.test_idx, splits.test_idx)
    assert len(round_trip.folds) == len(splits.folds)


def test_preprocessing_contract():
    df = load_clean()
    splits = make_splits(df)
    train_df = rows(df, splits.folds[0].train_idx)
    test_df = rows(df, splits.test_idx)

    preprocessor = Preprocessor().fit(train_df)
    train = preprocessor.transform(train_df)
    test = preprocessor.transform(test_df)

    assert train.X_tab.shape[0] == len(train_df)
    assert train.X_skills.shape == (len(train_df), 10)
    assert train.X_all.shape == (len(train_df), train.X_tab.shape[1] + 10)
    np.testing.assert_allclose(train.X_all, np.concatenate([train.X_tab, train.X_skills], axis=1))
    assert train.y.dtype == np.float32
    assert train.y.min() >= 0 and train.y.max() <= 1

    numeric_train = np.concatenate([train.X_tab, train.X_skills], axis=1)
    numeric_test = np.concatenate([test.X_tab, test.X_skills], axis=1)
    train_means = numeric_train.mean(axis=0)
    train_stds = numeric_train.std(axis=0)
    assert np.abs(train_means).max() < 0.05
    assert np.abs(train_stds - 1).max() < 0.10
    assert not np.allclose(numeric_test.mean(axis=0), 0, atol=0.05)

    forbidden = [COLS["risk_category"], COLS["job_title"]]
    assert not set(train.tab_names + train.skill_names).intersection(forbidden)


def test_skill_order_contract():
    df = load_clean()
    splits = make_splits(df)
    train_df = rows(df, splits.folds[0].train_idx)
    order = compute_skill_order(train_df)
    assert sorted(order) == sorted(COLS["skills"])
    assert len(order) == len(set(order)) == 10
    assert compute_skill_order(train_df) == order

    altered = train_df.copy()
    altered[COLS["target"]] = np.linspace(0, 1, len(altered))
    assert compute_skill_order(altered) == order

    features = Preprocessor(skill_order=order).fit(train_df).transform(train_df)
    assert features.skill_names == order
    assert features.X_skills.shape == (len(train_df), 10)


def test_shuffled_skill_order_is_seeded_and_valid():
    df = load_clean()
    splits = make_splits(df)
    train_df = rows(df, splits.folds[0].train_idx)
    order = compute_skill_order(train_df)
    first = shuffled_skill_order(42)
    second = shuffled_skill_order(42)
    different = shuffled_skill_order(43)
    assert first == second
    assert sorted(first) == sorted(COLS["skills"])
    assert first != different
    assert len(order) == 10


def test_linear_svr_coefficients_contract():
    df = load_clean()
    splits = make_splits(df)
    train_df = rows(df, splits.folds[0].train_idx)
    coefficients = linear_svr_coefficients(train_df)
    assert len(coefficients) == 15
    assert list(coefficients.columns) == ["feature", "coefficient"]
    magnitudes = coefficients["coefficient"].abs().to_numpy()
    assert np.all(magnitudes[:-1] >= magnitudes[1:])


def test_run_shuffled_control_contract():
    seen = []

    def train_eval_fn(skill_order):
        assert sorted(skill_order) == sorted(COLS["skills"])
        assert len(set(skill_order)) == 10
        seen.append(skill_order)
        return float(np.random.RandomState(42).rand())

    result = run_shuffled_control(train_eval_fn, n_shuffles=5, seed=SEED)
    assert len(seen) == 6
    assert "order" in result.columns
    assert "score" in result.columns
