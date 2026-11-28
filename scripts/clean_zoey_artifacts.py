"""Remove only known Zoey-generated outputs before a full reproduction."""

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
