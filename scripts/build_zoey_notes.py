"""Generate report-ready Zoey notes from committed artifacts."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ZOEY = ROOT / "artifacts" / "zoey"


def main():
    selected_svr = json.loads((ZOEY / "selected_svr.json").read_text(encoding="utf-8"))
    selected_cnn = json.loads((ZOEY / "selected_cnn.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(ZOEY / "oof_comparison.csv")
    manifest = json.loads((ZOEY / "models" / "manifest.json").read_text(encoding="utf-8"))

    rbf = selected_svr["best_rbf"]
    linear = selected_svr["best_linear"]
    table = comparison.to_markdown(index=False, floatfmt=".6f")
    lines = [
        "# Zoey Part 2 Notes",
        "",
        "## RBF/linear SVR search",
        "",
        (
            "I searched RBF and linear SVR configurations with five-fold cross-validation on the "
            "2,400-row 80% pool and aligned OOF predictions to stable row IDs. The RBF and linear "
            "candidates used fold features fit only within each fold."
        ),
        "",
        (
            f"Selected RBF: C={rbf['C']:.6f}, epsilon={rbf['epsilon']:.6f}, "
            f"gamma={rbf['gamma']}, CV RMSE={rbf['cv_rmse_mean']:.6f} "
            f"(sd={rbf['cv_rmse_sd']:.6f}). "
            f"Selected linear: C={linear['C']:.6f}, epsilon={linear['epsilon']:.6f}, "
            f"CV RMSE={linear['cv_rmse_mean']:.6f} (sd={linear['cv_rmse_sd']:.6f})."
        ),
        "",
        "## Dense branch and combining layers",
        "",
        (
            "The dense branch receives the standardized salary, experience, ordinal education, "
            "AI exposure, and tech-growth inputs. It feeds ReLU/dropout hidden stacks into a "
            "shared combining head with the positional 1D convolution branch. The final head "
            "uses ReLU then a sigmoid output."
        ),
        "",
        "## CNN tuning protocol",
        "",
        (
            f"I tested learning rates 1e-4, 3e-4, 1e-3, 3e-3, and 1e-2 for 150 epochs "
            f"using 2 seeds and all 5 folds. The selected learning rate is "
            f"{selected_cnn['lr']:.6g}; the selected fixed epoch is {selected_cnn['epochs']}, "
            f"with the within-0.5% flat region spanning epochs "
            f"{selected_cnn['flat_region'][0]}-{selected_cnn['flat_region'][1]}."
        ),
        "",
        "## OOF comparison",
        "",
        table,
        "",
        "## Caveats",
        "",
        "- The data are simulated; findings describe fit quality on this dataset, not real-world occupation outcomes.",
        "- Daniel's pipeline and Hussain's evaluation/analysis are real implementations; Hussain's metrics and legacy convolution branch remain stand-ins. CNN is excluded from the current submission.",
        "- Ordered skill clustering is recomputed on each fold's training rows for CV, while the team plan uses ordering conventions that should be reconciled after swaps.",
        "- The fixed final epoch was selected from 64%-size training folds and reused on the final 80% pool.",
        "- CNN uncertainty is represented across seeds and folds only.",
        "- The held-out test set was not used for tuning or reported metrics.",
        "",
        f"Final-fit split fingerprint: {manifest['split_fingerprint']}",
    ]
    (ROOT / "ZOEY_PART_NOTES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(ROOT / "ZOEY_PART_NOTES.md")


if __name__ == "__main__":
    main()
