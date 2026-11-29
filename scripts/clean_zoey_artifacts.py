"""Remove known Zoey-generated outputs before a full reproduction."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ZOeY_DIR = ROOT / "artifacts" / "zoey"
FILES = (
    "svr_cv_results.csv",
    "selected_svr.json",
    "svr_heatmap.png",
    "cnn_lr_cv_results.csv",
    "cnn_curves.png",
    "selected_cnn.json",
    "skill_corr.png",
    "oof_comparison.csv",
    "oof_comparison.md",
    "daniel_shuffled_control.csv",
    "selected_cnn_pre_mlp.json",
    "mlp_lr_cv_results.csv",
    "mlp_arch_cv_results.csv",
    "mlp_wd_cv_results.csv",
    "cnn_matched_cv_results.csv",
    "mlp_curves.png",
    "selected_mlp.json",
    "tuning_budget.md",
    "neural_comparison.csv",
    "neural_comparison.md",
    "neural_bootstrap.csv",
    "decision_outcome.md",
    ".neural_cv_cache_CNN_clustered.npz",
    ".neural_cv_cache_CNN_natural.npz",
    ".neural_cv_cache_MLP_natural.npz",
    ".neural_cv_cache_cnn_shuffled.npz",
)
MODEL_FILES = (
    "preprocessor.joblib",
    "svr_rbf.joblib",
    "svr_linear.joblib",
    "skill_order.joblib",
    "cnn_seed_0.pt",
    "cnn_seed_1.pt",
    "cnn_seed_2.pt",
    "cnn_seed_3.pt",
    "cnn_seed_4.pt",
    "mlp_seed_0.pt",
    "mlp_seed_1.pt",
    "mlp_seed_2.pt",
    "mlp_seed_3.pt",
    "mlp_seed_4.pt",
    "mlp_seed_0_config.json",
    "mlp_seed_1_config.json",
    "mlp_seed_2_config.json",
    "mlp_seed_3_config.json",
    "mlp_seed_4_config.json",
    "config.json",
    "manifest.json",
)


def main():
    for name in FILES:
        path = ZOeY_DIR / name
        if path.is_file():
            path.unlink()
    model_dir = ZOeY_DIR / "models"
    for name in MODEL_FILES:
        path = model_dir / name
        if path.is_file():
            path.unlink()
    print("Removed known Zoey-generated outputs.")


if __name__ == "__main__":
    main()
