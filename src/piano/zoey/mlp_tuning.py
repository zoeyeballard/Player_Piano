"""Fold-safe MLP cross-validation and learning-curve utilities."""

import numpy as np

from piano.zoey.cnn_tuning import CVResult, best_epoch_from_curves
from piano.zoey.data_access import fold_features
from piano.zoey.train import fit_mlp, predict_mlp_model


def _pool_row_ids(splits):
    return np.asarray(sorted({
        int(row_id)
        for fold in splits.folds
        for row_id in fold.val_idx
    }), dtype=np.int64)


def cv_mlp(cfg, df, splits, seeds=(0,)) -> CVResult:
    """Train one MLP per seed/fold and return aligned OOF predictions."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one seed is required")
    oof_row_ids = _pool_row_ids(splits)
    oof_pred = np.full((len(seeds), len(oof_row_ids)), np.nan, dtype=np.float64)
    per_seed_fold_rmse = np.empty((len(seeds), len(splits.folds)), dtype=np.float64)

    for seed_i, seed in enumerate(seeds):
        for fold_i in range(len(splits.folds)):
            fold = fold_features(df, splits, fold_i, order_mode="natural")
            model, _ = fit_mlp(
                cfg,
                fold.train,
                fold.val,
                seed=seed,
                epochs=cfg.epochs,
                device="cpu",
            )
            prediction = predict_mlp_model(model, fold.val, device="cpu")
            per_seed_fold_rmse[seed_i, fold_i] = float(
                np.sqrt(np.mean((prediction - fold.val.y) ** 2))
            )
            positions = np.searchsorted(oof_row_ids, fold.val_ids)
            oof_pred[seed_i, positions] = prediction

    if not np.isfinite(oof_pred).all():
        raise RuntimeError("MLP OOF predictions did not cover every pool row")
    return CVResult(
        per_seed_fold_rmse=per_seed_fold_rmse,
        mean_rmse=float(per_seed_fold_rmse.mean()),
        sd_rmse=float(per_seed_fold_rmse.std(ddof=1)),
        oof_pred=oof_pred,
        oof_row_ids=oof_row_ids,
    )


def cv_mlp_curves(cfg, df, splits, max_epochs=150, seeds=(0,)) -> dict:
    """Record train and validation RMSE for each seed/fold/epoch."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one seed is required")
    val_rmse = np.empty((len(seeds), len(splits.folds), max_epochs), dtype=np.float64)
    train_rmse = np.empty_like(val_rmse)

    for seed_i, seed in enumerate(seeds):
        for fold_i in range(len(splits.folds)):
            fold = fold_features(df, splits, fold_i, order_mode="natural")
            _, history = fit_mlp(
                cfg,
                fold.train,
                fold.val,
                seed=seed,
                epochs=max_epochs,
                device="cpu",
            )
            train_rmse[seed_i, fold_i] = np.asarray(history["train_rmse"])
            val_rmse[seed_i, fold_i] = np.asarray(history["val_rmse"])
    return {"val_rmse": val_rmse, "train_rmse": train_rmse}
