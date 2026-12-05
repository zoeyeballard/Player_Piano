# STAND-IN API scaffold (written by Zoey).
"""Zoey CNN cross-validation tuning API."""

from dataclasses import dataclass
import numpy as np


@dataclass
class CVResult:
    per_seed_fold_rmse: np.ndarray
    mean_rmse: float
    sd_rmse: float
    oof_pred: np.ndarray
    oof_row_ids: np.ndarray


def cv_cnn(
    cfg,
    df,
    splits,
    seeds=(0,),
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> CVResult:
    from piano.zoey.train import fit_cnn, predict
    from piano.zoey.data_access import fold_features
    from piano.hussain.metrics import rmse

    per_seed_fold = []
    pool_count = sum(len(fold.val_idx) for fold in getattr(df, "folds", [])) if False else len(
        set(
            int(x)
            for fold in getattr(splits, "folds", [])
            for x in np.concatenate([fold.train_idx, fold.val_idx])
        )
    )
    oof = np.full(pool_count, np.nan, dtype=np.float64)
    oof_ids = np.asarray(sorted(set(
        int(x)
        for fold in splits.folds
        for x in np.concatenate([fold.train_idx, fold.val_idx])
    )), dtype=np.int64)

    for seed in seeds:
        for fold_i, fold_split in enumerate(splits.folds):
            fold = fold_features(
                df,
                splits,
                fold_i,
                order_mode=order_mode,
                skill_order=skill_order,
                shuffle_seed=shuffle_seed,
            )
            model, _ = fit_cnn(
                cfg,
                fold.train,
                fold.val,
                seed=seed,
                epochs=cfg.epochs,
                device="cpu",
            )
            pred = predict(model, fold.val, device="cpu")
            per_seed_fold.append(rmse(fold.val.y, pred))
            for row_id, value in zip(fold.val_ids, pred):
                position = np.searchsorted(oof_ids, int(row_id))
                oof[position] = value

    if np.isnan(oof).any():
        raise RuntimeError("CV OOF predictions did not cover the full pool")
    values = np.asarray(per_seed_fold, dtype=np.float64).reshape(len(tuple(seeds)), len(splits.folds))
    return CVResult(
        per_seed_fold_rmse=values,
        mean_rmse=float(values.mean()),
        sd_rmse=float(values.std(ddof=1)),
        oof_pred=oof,
        oof_row_ids=oof_ids,
    )


def cv_curves(
    cfg,
    df,
    splits,
    max_epochs=150,
    seeds=(0,),
    order_mode="clustered",
    skill_order=None,
    shuffle_seed=0,
) -> dict:
    from piano.zoey.train import fit_cnn
    from piano.zoey.data_access import fold_features

    val_curve = np.empty((len(tuple(seeds)), len(splits.folds), max_epochs), dtype=np.float64)
    train_curve = np.empty_like(val_curve)
    for seed_i, seed in enumerate(seeds):
        for fold_i in range(len(splits.folds)):
            fold = fold_features(
                df,
                splits,
                fold_i,
                order_mode=order_mode,
                skill_order=skill_order,
                shuffle_seed=shuffle_seed,
            )
            _, history = fit_cnn(
                cfg,
                fold.train,
                fold.val,
                seed=seed,
                epochs=max_epochs,
                device="cpu",
            )
            train_curve[seed_i, fold_i, :] = np.asarray(history["train_rmse"])
            val_curve[seed_i, fold_i, :] = np.asarray(history["val_rmse"])
    return {"val_rmse": val_curve, "train_rmse": train_curve}


def best_epoch_from_curves(curves, smooth=5) -> tuple[int, float]:
    val = np.asarray(curves["val_rmse"], dtype=np.float64)
    if val.ndim != 3:
        raise ValueError("val_rmse must have shape (n_seeds,n_folds,max_epochs)")
    mean_curve = val.mean(axis=(0, 1))
    width = max(1, min(int(smooth), len(mean_curve)))
    kernel = np.ones(width, dtype=np.float64) / width
    left = width // 2
    right = width - 1 - left
    padded = np.pad(mean_curve, (left, right), mode="edge")
    smoothed = np.convolve(padded, kernel, mode="valid")
    index = int(np.argmin(smoothed))
    return index + 1, float(smoothed[index])
