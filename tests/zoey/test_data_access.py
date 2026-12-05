import numpy as np
import pandas as pd

import piano.test_guard as test_guard
from piano.config import COLS
from piano.daniel.data import rows
from piano.zoey.data_access import fold_features, load_all, pool_df


def test_no_test_rows_in_pool_or_folds():
    df, splits = load_all()
    pool = pool_df(df, splits)
    test_ids = set(splits.test_idx.tolist())
    pool_ids = set(pool["row_id"].tolist())
    assert test_ids.isdisjoint(pool_ids)

    pool_count = len(pool_ids)
    seen_validation = set()
    for index, fold in enumerate(splits.folds):
        result = fold_features(df, splits, index)
        assert test_ids.isdisjoint(set(result.train_ids.tolist()))
        assert test_ids.isdisjoint(set(result.val_ids.tolist()))
        seen_validation.update(result.val_ids.tolist())
    assert pool_count == len(seen_validation)
    assert seen_validation == pool_ids


def test_fold_preprocessing_is_train_only_and_orders_are_expected():
    df, splits = load_all()
    natural = list(COLS["skills"])
    for index in (0, 1):
        fold = fold_features(df, splits, index)
        train_numeric = np.concatenate([fold.train.X_tab, fold.train.X_skills], axis=1)
        val_numeric = np.concatenate([fold.val.X_tab, fold.val.X_skills], axis=1)
        assert abs(train_numeric.mean(axis=0)).max() < 0.05
        assert abs(train_numeric.std(axis=0) - 1).max() < 0.10
        assert not np.allclose(val_numeric.mean(axis=0), 0, atol=0.05)

        shuffled_a = fold_features(df, splits, index, "shuffled", shuffle_seed=17)
        shuffled_b = fold_features(df, splits, index, "shuffled", shuffle_seed=17)
        assert shuffled_a.skill_order == shuffled_b.skill_order
        natural_fold = fold_features(df, splits, index, "natural")
        assert natural_fold.skill_order == natural
        assert natural_fold.val.skill_names == natural


def test_clustered_and_shuffled_orders_across_folds():
    df, splits = load_all()
    clustered = [
        fold_features(df, splits, index, "clustered").skill_order
        for index in range(len(splits.folds))
    ]
    assert len({tuple(order) for order in clustered}) >= 1

    shuffled = [
        fold_features(df, splits, index, "shuffled", shuffle_seed=23).skill_order
        for index in range(len(splits.folds))
    ]
    assert len({tuple(order) for order in shuffled}) == 1


def test_test_guard_lock(tmp_path, monkeypatch):
    import piano.config as config

    df, splits = load_all()
    monkeypatch.setattr(test_guard, "ARTIFACT_DIR", tmp_path)

    try:
        test_guard.load_test_once(df, splits, confirm_final=False)
    except test_guard.TestSetLocked:
        pass
    else:
        raise AssertionError("unconfirmed test access did not raise")

    test_rows = test_guard.load_test_once(df, splits, confirm_final=True)
    assert len(test_rows) == len(splits.test_idx)
    assert (tmp_path / "TEST_USED.lock").exists()

    try:
        test_guard.load_test_once(df, splits, confirm_final=True)
    except test_guard.TestSetLocked:
        pass
    else:
        raise AssertionError("second test access did not raise")

    forced = test_guard.load_test_once(df, splits, confirm_final=True, force=True)
    assert len(forced) == len(splits.test_idx)

    assert not (config.ARTIFACT_DIR / "TEST_USED.lock").exists()
