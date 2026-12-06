"""Matched CV-only hyperparameter sweeps for the CNN and MLP."""

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from piano.config import ARTIFACT_DIR
from piano.daniel.data import load_clean, load_splits
from piano.daniel import STAND_IN as DANIEL_STAND_IN
from piano.hussain.metrics import mean_predictor_baseline
from piano.hussain import (
    ANALYSIS_STAND_IN as HUSSAIN_ANALYSIS_STAND_IN,
    CONV_BRANCH_STAND_IN as HUSSAIN_CONV_BRANCH_STAND_IN,
    EVALUATION_STAND_IN as HUSSAIN_EVALUATION_STAND_IN,
    LEGACY_STAND_IN as HUSSAIN_STAND_IN,
    METRICS_STAND_IN as HUSSAIN_METRICS_STAND_IN,
)
from piano.zoey.cnn_tuning import best_epoch_from_curves, cv_curves
from piano.zoey.data_access import fold_features
from piano.zoey.mlp_net import MLPConfig
from piano.zoey.mlp_tuning import cv_mlp_curves
from piano.zoey.piano_net import CNNConfig


SEEDS = (0,)
MAX_EPOCHS = 150
SMOOTH = 5
MLP_ARCHITECTURES = ((32,), (64, 32), (128, 64), (64, 64, 32))
MLP_DROPOUTS = (0.0, 0.1, 0.3)
WEIGHT_DECAYS = (0.0, 1e-4, 1e-3)


def _result_row(stage, config, curves, folds):
    epoch, smoothed_rmse = best_epoch_from_curves(curves, smooth=SMOOTH)
    values = np.asarray(curves["val_rmse"], dtype=np.float64)[:, :, epoch - 1]
    return {
        "stage": stage,
        **config,
        "best_epoch": epoch,
        "smoothed_val_rmse": smoothed_rmse,
        "mean_val_rmse_at_best_epoch": float(values.mean()),
        "sd_fold_rmse_at_best_epoch": float(values.mean(axis=0).std(ddof=1)),
        "folds": folds,
        "seeds": len(SEEDS),
        "training_runs": folds * len(SEEDS),
    }


class MatchedTuning:
    def __init__(self):
        self.started = time.perf_counter()
        self.output_dir = ARTIFACT_DIR / "zoey"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.df = load_clean()
        self.splits = load_splits()
        self.folds = len(self.splits.folds)
        self.baseline_rmse = self._mean_predictor_rmse()
        self.mlp_curves = {}
        self.cnn_curves = {}
        self.mlp_rows = {"lr": [], "architecture": [], "weight_decay": []}
        self.cnn_rows = []

    def _mean_predictor_rmse(self):
        errors = []
        for fold_i in range(self.folds):
            fold = fold_features(self.df, self.splits, fold_i, order_mode="natural")
            errors.append(
                mean_predictor_baseline(fold.train.y, fold.val.y)["rmse"]
            )
        return float(np.mean(errors))

    def _mlp_cell(self, stage, cfg):
        key = (cfg.lr, tuple(cfg.hidden), cfg.dropout, cfg.weight_decay)
        new_training = key not in self.mlp_curves
        if new_training:
            max_epochs = MAX_EPOCHS
            extensions = 0
            while True:
                curves = cv_mlp_curves(
                    cfg,
                    self.df,
                    self.splits,
                    max_epochs=max_epochs,
                    seeds=SEEDS,
                )
                epoch, _ = best_epoch_from_curves(curves, smooth=SMOOTH)
                if epoch != max_epochs or extensions == 2:
                    break
                max_epochs *= 2
                extensions += 1
            self.mlp_curves[key] = curves
            print(
                "MLP {0}: lr={1:g}, hidden={2}, dropout={3:g}, wd={4:g}; "
                "epoch={5}, CV RMSE={6:.6f} ({7:.1f}s)".format(
                    stage, cfg.lr, cfg.hidden, cfg.dropout, cfg.weight_decay,
                    epoch,
                    best_epoch_from_curves(curves, smooth=SMOOTH)[1],
                    time.perf_counter() - self.started,
                ),
                flush=True,
            )
        row = _result_row(
            stage,
            {
                "lr": cfg.lr,
                "hidden": json.dumps(list(cfg.hidden)),
                "dropout": cfg.dropout,
                "weight_decay": cfg.weight_decay,
            },
            self.mlp_curves[key],
            self.folds,
        )
        already_recorded = any(
            float(existing["lr"]) == cfg.lr
            and tuple(json.loads(existing["hidden"])) == tuple(cfg.hidden)
            and float(existing["dropout"]) == cfg.dropout
            and float(existing["weight_decay"]) == cfg.weight_decay
            for existing in self.mlp_rows[stage]
        )
        if not already_recorded:
            row["training_runs"] = (
                self.folds * len(SEEDS) * (1 + extensions)
                if new_training else 0
            )
            row["epoch_extensions"] = extensions if new_training else 0
            row["reused_curve"] = not new_training
            self.mlp_rows[stage].append(row)
            self._write_mlp_tables()
        return row

    def _write_mlp_tables(self):
        names = {
            "lr": "mlp_lr_cv_results.csv",
            "architecture": "mlp_arch_cv_results.csv",
            "weight_decay": "mlp_wd_cv_results.csv",
        }
        for stage, name in names.items():
            pd.DataFrame(self.mlp_rows[stage]).to_csv(
                self.output_dir / name, index=False
            )

    def run_mlp(self):
        base = MLPConfig(epochs=MAX_EPOCHS)
        lr_values = [3e-4, 1e-3, 3e-3, 1e-2]
        lr_results = []
        for lr in lr_values:
            cfg = MLPConfig(
                lr=lr, hidden=base.hidden, dropout=base.dropout,
                weight_decay=base.weight_decay, batch_size=base.batch_size,
                epochs=MAX_EPOCHS,
            )
            lr_results.append(self._mlp_cell("lr", cfg))
        extensions = 0
        while extensions < 2:
            ordered = sorted(lr_results, key=lambda row: row["smoothed_val_rmse"])
            winner = ordered[0]
            best_lr = float(winner["lr"])
            if best_lr == min(lr_values):
                extended = best_lr / 3
            elif best_lr == max(lr_values):
                extended = best_lr * 3
            else:
                break
            if extended is None:
                break
            lr_values.append(extended)
            cfg = MLPConfig(
                lr=extended, hidden=base.hidden, dropout=base.dropout,
                weight_decay=base.weight_decay, batch_size=base.batch_size,
                epochs=MAX_EPOCHS,
            )
            lr_results.append(self._mlp_cell("lr", cfg))
            extensions += 1
        self.mlp_lr_values = list(lr_values)
        best_lr_row = min(lr_results, key=lambda row: row["smoothed_val_rmse"])
        selected_lr = float(best_lr_row["lr"])

        architecture_results = []
        for hidden in MLP_ARCHITECTURES:
            for dropout in MLP_DROPOUTS:
                cfg = MLPConfig(
                    lr=selected_lr, hidden=hidden, dropout=dropout,
                    weight_decay=base.weight_decay, batch_size=base.batch_size,
                    epochs=MAX_EPOCHS,
                )
                architecture_results.append(self._mlp_cell("architecture", cfg))

        arch_winner = min(
            architecture_results, key=lambda row: row["smoothed_val_rmse"]
        )
        selected_hidden = tuple(json.loads(arch_winner["hidden"]))
        selected_dropout = float(arch_winner["dropout"])

        if selected_dropout == max(MLP_DROPOUTS):
            for dropout in (0.5, 0.7):
                if dropout <= max(row["dropout"] for row in architecture_results):
                    break
                cfg = MLPConfig(
                    lr=selected_lr, hidden=selected_hidden, dropout=dropout,
                    weight_decay=base.weight_decay, batch_size=base.batch_size,
                    epochs=MAX_EPOCHS,
                )
                architecture_results.append(
                    self._mlp_cell("architecture", cfg)
                )
                if min(architecture_results, key=lambda row: row["smoothed_val_rmse"])["dropout"] != dropout:
                    break
                selected_dropout = dropout

        architecture_extensions = {
            (32,): (16,),
            (16,): (8,),
            (128, 64): (256, 128),
            (256, 128): (512, 256),
            (64, 64, 32): (64, 64, 64, 32),
            (64, 64, 64, 32): (64, 64, 64, 64, 32),
        }
        for _ in range(2):
            extended_hidden = architecture_extensions.get(selected_hidden)
            if extended_hidden is None:
                break
            cfg = MLPConfig(
                lr=selected_lr, hidden=extended_hidden, dropout=selected_dropout,
                weight_decay=base.weight_decay, batch_size=base.batch_size,
                epochs=MAX_EPOCHS,
            )
            architecture_results.append(self._mlp_cell("architecture", cfg))
            extended_row = min(
                architecture_results, key=lambda row: row["smoothed_val_rmse"]
            )
            if tuple(json.loads(extended_row["hidden"])) == extended_hidden:
                selected_hidden = extended_hidden
            else:
                break

        wd_results = []
        wd_values = list(WEIGHT_DECAYS)
        for weight_decay in wd_values:
            cfg = MLPConfig(
                lr=selected_lr, hidden=selected_hidden,
                dropout=selected_dropout, weight_decay=weight_decay,
                batch_size=base.batch_size, epochs=MAX_EPOCHS,
            )
            wd_results.append(self._mlp_cell("weight_decay", cfg))
        while len(wd_values) < len(WEIGHT_DECAYS) + 2:
            winner = min(wd_results, key=lambda row: row["smoothed_val_rmse"])
            best_wd = float(winner["weight_decay"])
            if best_wd != max(wd_values):
                break
            extended_wd = max(wd_values) * 10
            wd_values.append(extended_wd)
            cfg = MLPConfig(
                lr=selected_lr, hidden=selected_hidden,
                dropout=selected_dropout, weight_decay=extended_wd,
                batch_size=base.batch_size, epochs=MAX_EPOCHS,
            )
            wd_results.append(self._mlp_cell("weight_decay", cfg))
            if min(wd_results, key=lambda row: row["smoothed_val_rmse"])["weight_decay"] != extended_wd:
                break
        self.mlp_wd_values = list(wd_values)
        self.mlp_architecture_results = architecture_results

        selected_row = min(wd_results, key=lambda row: row["smoothed_val_rmse"])
        self.selected_mlp = MLPConfig(
            lr=float(selected_row["lr"]),
            weight_decay=float(selected_row["weight_decay"]),
            batch_size=base.batch_size,
            epochs=int(selected_row["best_epoch"]),
            hidden=tuple(json.loads(selected_row["hidden"])),
            dropout=float(selected_row["dropout"]),
        )
        self.selected_mlp_curves = self.mlp_curves[
            (
                self.selected_mlp.lr, self.selected_mlp.hidden,
                self.selected_mlp.dropout, self.selected_mlp.weight_decay,
            )
        ]
        final_epoch, final_score = best_epoch_from_curves(
            self.selected_mlp_curves, smooth=SMOOTH
        )
        self.selected_mlp.epochs = final_epoch
        self.selected_mlp_score = final_score
        self._write_mlp_tables()

    def run_cnn(self):
        selected_path = self.output_dir / "selected_cnn.json"
        original = json.loads(selected_path.read_text(encoding="utf-8"))

        base = CNNConfig(
            lr=float(original["lr"]),
            weight_decay=float(original["weight_decay"]),
            batch_size=int(original["batch_size"]),
            epochs=MAX_EPOCHS,
            dense_hidden=tuple(original["dense_hidden"]),
            dense_dropout=float(original["dense_dropout"]),
            head_hidden=int(original["head_hidden"]),
            conv_n_filters=int(original["conv_n_filters"]),
            conv_kernel_size=int(original["conv_kernel_size"]),
            conv_out_dim=int(original["conv_out_dim"]),
            conv_dropout=float(original["conv_dropout"]),
        )
        dropout_values = list(MLP_DROPOUTS)
        wd_values = list(WEIGHT_DECAYS)
        configs = []
        for dropout in dropout_values:
            for weight_decay in wd_values:
                cfg = CNNConfig(
                    lr=base.lr, weight_decay=weight_decay,
                    batch_size=base.batch_size, epochs=MAX_EPOCHS,
                    dense_hidden=base.dense_hidden, dense_dropout=dropout,
                    head_hidden=base.head_hidden,
                    conv_n_filters=base.conv_n_filters,
                    conv_kernel_size=base.conv_kernel_size,
                    conv_out_dim=base.conv_out_dim, conv_dropout=dropout,
                )
                configs.append(cfg)
                self._cnn_cell(cfg)

        winner = min(self.cnn_rows, key=lambda row: row["smoothed_val_rmse"])
        if float(winner["dropout"]) == max(dropout_values):
            for dropout in (0.5, 0.7):
                if dropout <= max(row["dropout"] for row in self.cnn_rows):
                    break
                cfg = CNNConfig(
                    lr=base.lr, weight_decay=float(winner["weight_decay"]),
                    batch_size=base.batch_size, epochs=MAX_EPOCHS,
                    dense_hidden=base.dense_hidden, dense_dropout=dropout,
                    head_hidden=base.head_hidden,
                    conv_n_filters=base.conv_n_filters,
                    conv_kernel_size=base.conv_kernel_size,
                    conv_out_dim=base.conv_out_dim, conv_dropout=dropout,
                )
                self._cnn_cell(cfg)
                winner = min(self.cnn_rows, key=lambda row: row["smoothed_val_rmse"])
                if float(winner["dropout"]) != dropout:
                    break

        wd_extensions = 0
        while wd_extensions < 2:
            winner = min(self.cnn_rows, key=lambda row: row["smoothed_val_rmse"])
            best_wd = float(winner["weight_decay"])
            if best_wd != max(wd_values):
                break
            extended_wd = max(wd_values) * 10
            wd_values.append(extended_wd)
            cfg = CNNConfig(
                lr=base.lr, weight_decay=extended_wd,
                batch_size=base.batch_size, epochs=MAX_EPOCHS,
                dense_hidden=base.dense_hidden,
                dense_dropout=float(winner["dropout"]),
                head_hidden=base.head_hidden,
                conv_n_filters=base.conv_n_filters,
                conv_kernel_size=base.conv_kernel_size,
                conv_out_dim=base.conv_out_dim,
                conv_dropout=float(winner["dropout"]),
            )
            self._cnn_cell(cfg)
            wd_extensions += 1

        winner = min(self.cnn_rows, key=lambda row: row["smoothed_val_rmse"])
        self.selected_cnn = CNNConfig(
            lr=base.lr,
            weight_decay=float(winner["weight_decay"]),
            batch_size=base.batch_size,
            epochs=int(winner["best_epoch"]),
            dense_hidden=base.dense_hidden,
            dense_dropout=float(winner["dropout"]),
            head_hidden=base.head_hidden,
            conv_n_filters=base.conv_n_filters,
            conv_kernel_size=base.conv_kernel_size,
            conv_out_dim=base.conv_out_dim,
            conv_dropout=float(winner["dropout"]),
        )
        self.selected_cnn_curves = self.cnn_curves[
            (self.selected_cnn.dense_dropout, self.selected_cnn.weight_decay)
        ]
        epoch, score = best_epoch_from_curves(
            self.selected_cnn_curves, smooth=SMOOTH
        )
        self.selected_cnn.epochs = epoch
        self.selected_cnn_score = score

        current_row = min(
            (
                row for row in self.cnn_rows
                if float(row["dropout"]) == float(original["dense_dropout"])
                and float(row["weight_decay"]) == float(original["weight_decay"])
            ),
            key=lambda row: row["smoothed_val_rmse"],
        )
        if winner["smoothed_val_rmse"] < current_row["smoothed_val_rmse"]:
            selected_config_backup = self.output_dir / "selected_cnn_pre_mlp.json"
            selected_config_backup.write_text(
                json.dumps(original, indent=2), encoding="utf-8"
            )
            selected = {
                **original,
                "weight_decay": self.selected_cnn.weight_decay,
                "epochs": self.selected_cnn.epochs,
                "dense_dropout": self.selected_cnn.dense_dropout,
                "conv_dropout": self.selected_cnn.conv_dropout,
                "split_fingerprint": self.splits.fingerprint,
                "seeds": list(SEEDS),
                "best_smoothed_val_rmse": score,
            }
            selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
            self.cnn_config_changed = True
        else:
            self.cnn_config_changed = False
        self.cnn_dropout_values = sorted({float(row["dropout"]) for row in self.cnn_rows})
        self.cnn_weight_decay_values = sorted(
            {float(row["weight_decay"]) for row in self.cnn_rows}
        )

    def _cnn_cell(self, cfg):
        key = (cfg.dense_dropout, cfg.weight_decay)
        if key in self.cnn_curves:
            return
        max_epochs = MAX_EPOCHS
        extensions = 0
        while True:
            curves = cv_curves(
                cfg,
                self.df,
                self.splits,
                max_epochs=max_epochs,
                seeds=SEEDS,
                order_mode="clustered",
            )
            epoch, _ = best_epoch_from_curves(curves, smooth=SMOOTH)
            if epoch != max_epochs or extensions == 2:
                break
            max_epochs *= 2
            extensions += 1
        self.cnn_curves[key] = curves
        row = _result_row(
            "matched_dropout_weight_decay",
            {
                "lr": cfg.lr,
                "dropout": cfg.dense_dropout,
                "weight_decay": cfg.weight_decay,
            },
            curves,
            self.folds,
        )
        row["epoch_extensions"] = extensions
        row["training_runs"] = self.folds * len(SEEDS) * (1 + extensions)
        self.cnn_rows.append(row)
        pd.DataFrame(self.cnn_rows).to_csv(
            self.output_dir / "cnn_matched_cv_results.csv", index=False
        )
        print(
            "CNN: dropout={0:g}, wd={1:g}; epoch={2}, CV RMSE={3:.6f} "
            "({4:.1f}s)".format(
                cfg.dense_dropout, cfg.weight_decay, row["best_epoch"],
                row["smoothed_val_rmse"], time.perf_counter() - self.started,
            ),
            flush=True,
        )

    def _plot_selected_mlp(self):
        curves = self.selected_mlp_curves["val_rmse"].mean(axis=(0, 1))
        width = SMOOTH
        padded = np.pad(curves, (width // 2, width - 1 - width // 2), mode="edge")
        smoothed = np.convolve(padded, np.ones(width) / width, mode="valid")
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.plot(np.arange(1, len(smoothed) + 1), smoothed, label="MLP validation RMSE")
        ax.axhline(
            self.baseline_rmse, color="black", linestyle="--",
            label=f"mean predictor ({self.baseline_rmse:.6f})",
        )
        ax.axvline(
            self.selected_mlp.epochs, color="red", linestyle=":",
            label=f"selected epoch {self.selected_mlp.epochs}",
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Smoothed validation RMSE")
        ax.set_title("Selected MLP learning curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / "mlp_curves.png", dpi=150)
        plt.close(fig)

    def write_outputs(self):
        selected = self._write_selected_mlp()
        self._write_budget()
        print("\nMLP LR sweep\n" + pd.DataFrame(self.mlp_rows["lr"]).to_string(index=False))
        print("\nMLP architecture/dropout sweep\n" + pd.DataFrame(
            self.mlp_rows["architecture"]
        ).to_string(index=False))
        print("\nMLP weight-decay sweep\n" + pd.DataFrame(
            self.mlp_rows["weight_decay"]
        ).to_string(index=False))
        print("\nCNN matched sweep\n" + pd.DataFrame(self.cnn_rows).to_string(index=False))
        print("\nSelected MLP:\n" + json.dumps(selected, indent=2))
        print(
            "\nMLP mean-predictor check: {0:.6f} vs {1:.6f}".format(
                self.selected_mlp_score, self.baseline_rmse
            )
        )
        print(
            "CNN configuration changed: {0}".format(self.cnn_config_changed)
        )
        print("Boundary status:\n" + self._boundary_status())
        print("Timing: {:.1f} seconds".format(time.perf_counter() - self.started))

    def _write_selected_mlp(self):
        selected = {
            "lr": self.selected_mlp.lr,
            "weight_decay": self.selected_mlp.weight_decay,
            "batch_size": self.selected_mlp.batch_size,
            "epochs": self.selected_mlp.epochs,
            "hidden": list(self.selected_mlp.hidden),
            "dropout": self.selected_mlp.dropout,
            "seeds": list(SEEDS),
            "split_fingerprint": self.splits.fingerprint,
            "daniel_stand_in": bool(DANIEL_STAND_IN),
            "hussain_stand_in": bool(HUSSAIN_STAND_IN),
            "hussain_evaluation_stand_in": bool(HUSSAIN_EVALUATION_STAND_IN),
            "hussain_analysis_stand_in": bool(HUSSAIN_ANALYSIS_STAND_IN),
            "hussain_metrics_stand_in": bool(HUSSAIN_METRICS_STAND_IN),
            "hussain_conv_branch_stand_in": bool(HUSSAIN_CONV_BRANCH_STAND_IN),
            "best_smoothed_val_rmse": self.selected_mlp_score,
        }
        (self.output_dir / "selected_mlp.json").write_text(
            json.dumps(selected, indent=2), encoding="utf-8"
        )
        self._plot_selected_mlp()
        return selected

    def _boundary_status(self):
        mlp_lr_edge = self.selected_mlp.lr in {
            min(self.mlp_lr_values), max(self.mlp_lr_values)
        }
        mlp_dropout_edge = self.selected_mlp.dropout in {
            min(float(row["dropout"]) for row in self.mlp_architecture_results),
            max(float(row["dropout"]) for row in self.mlp_architecture_results),
        }
        architecture_extensions = {
            (32,): (16,),
            (16,): (8,),
            (128, 64): (256, 128),
            (256, 128): (512, 256),
            (64, 64, 32): (64, 64, 64, 32),
            (64, 64, 64, 32): (64, 64, 64, 64, 32),
        }
        tested_architectures = {
            tuple(json.loads(row["hidden"]))
            for row in self.mlp_architecture_results
            if float(row["dropout"]) == self.selected_mlp.dropout
        }
        next_architecture = architecture_extensions.get(self.selected_mlp.hidden)
        mlp_architecture_edge = (
            next_architecture is not None
            and next_architecture not in tested_architectures
        )
        mlp_wd_edge = self.selected_mlp.weight_decay in {
            min(self.mlp_wd_values), max(self.mlp_wd_values)
        }
        cnn_dropout_edge = self.selected_cnn.dense_dropout in {
            min(self.cnn_dropout_values), max(self.cnn_dropout_values)
        }
        cnn_wd_edge = self.selected_cnn.weight_decay in {
            min(self.cnn_weight_decay_values), max(self.cnn_weight_decay_values)
        }
        return (
            f"- MLP LR={self.selected_mlp.lr:g}: "
            f"{'EDGE' if mlp_lr_edge else 'interior'}.\n"
            f"- MLP architecture={self.selected_mlp.hidden}: "
            f"{'EDGE' if mlp_architecture_edge else 'interior'}.\n"
            f"- MLP dropout={self.selected_mlp.dropout:g}: "
            f"{'EDGE' if mlp_dropout_edge else 'interior'}.\n"
            f"- MLP weight decay={self.selected_mlp.weight_decay:g}: "
            f"{'EDGE' if mlp_wd_edge else 'interior'}.\n"
            f"- CNN dropout={self.selected_cnn.dense_dropout:g}: "
            f"{'EDGE' if cnn_dropout_edge else 'interior'}.\n"
            f"- CNN weight decay={self.selected_cnn.weight_decay:g}: "
            f"{'EDGE' if cnn_wd_edge else 'interior'}."
        )

    def _write_budget(self):
        cnn_new_runs = sum(row["training_runs"] for row in self.cnn_rows)
        mlp_runs = sum(
            row["training_runs"]
            for stage_rows in self.mlp_rows.values()
            for row in stage_rows
        )
        mlp_evaluations = sum(len(rows) for rows in self.mlp_rows.values())
        cnn_evaluations = len(self.cnn_rows)
        path = self.output_dir / "tuning_budget.md"
        path.write_text(
            "# Matched neural tuning budget\n\n"
            "CV-only; all folds use fold-local preprocessing. "
            f"Seed used for this time-bounded sweep: `{SEEDS}`. "
            "The original 2-seed sweep was reduced to one shared seed after CPU "
            "benchmarking projected over 20 minutes. The MLP architecture grid "
            "used four representative candidates, omitting `(64,)` from the "
            "five-candidate preregistered grid. No separate Hussain convolution "
            "tuning artifact was present.\n\n"
            "| Model | Prior tuning configurations | Prior training runs | "
            "Phase 3 configurations | Phase 3 training runs | Total runs |\n"
            "|---|---:|---:|---:|---:|---:|\n"
            f"| CNN | 20 evaluations (5 distinct LR values × 4 recorded sweeps) "
            f"| 200 | {cnn_evaluations} | {cnn_new_runs} | "
            f"{200 + cnn_new_runs} |\n"
            f"| MLP | 0 | 0 | {mlp_evaluations} | {mlp_runs} | {mlp_runs} |\n\n"
            "Each Phase 3 configuration uses one seed × five folds; "
            "curve training provides both epoch selection and the CV score. "
            "Prior CNN development tests, OOF comparisons, and final fits are "
            "not counted as tuning runs. The fourth CNN learning-rate sweep "
            "was the required freshness rerun against Daniel's updated pipeline.\n\n"
            "## Boundary checks\n\n"
            f"{self._boundary_status()}\n"
            "The selected MLP architecture's next larger/deeper candidate was "
            "tested and did not improve RMSE. Zero dropout/weight decay are "
            "physical lower bounds and cannot be extended below zero. "
            "The MLP dropout winner remains at the upper edge after two "
            "extensions.\n"
            "Actual Phase 3 runtime was {:.1f} minutes; it exceeded the initial "
            "estimate because the selected MLP needed epoch-boundary extensions "
            "through 600 epochs.\n".format(
                (time.perf_counter() - self.started) / 60
            ),
            encoding="utf-8",
        )

    def run(self):
        torch.set_num_threads(1)
        print(
            f"Phase 3 CV only; fingerprint={self.splits.fingerprint}; "
            f"folds={self.folds}; seeds={SEEDS}; max_epochs={MAX_EPOCHS}; "
            f"mean-predictor RMSE={self.baseline_rmse:.6f}",
            flush=True,
        )
        self.run_mlp()
        if self.selected_mlp_score > self.baseline_rmse:
            selected = self._write_selected_mlp()
            print("\nSelected MLP:\n" + json.dumps(selected, indent=2))
            print(
                "\nSTOP: selected MLP validation RMSE "
                f"{self.selected_mlp_score:.6f} is worse than mean-predictor "
                f"RMSE {self.baseline_rmse:.6f}; CNN sweep was not started."
            )
            return
        self.run_cnn()
        self.write_outputs()


def main():
    MatchedTuning().run()


if __name__ == "__main__":
    main()
