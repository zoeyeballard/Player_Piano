"""Build the thin Zoey model-tuning notebook."""

import nbformat as nbf
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "zoey_model_tuning.ipynb"


def markdown(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        markdown("# Zoey Model Tuning\n\nSaved-artifact notebook. This notebook does not access test rows."),
        code("RERUN = False\nprint('RERUN:', RERUN)"),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import piano.daniel as daniel\n"
            "import piano.hussain as hussain\n"
            "from piano.daniel.data import load_splits\n"
            "repo_root = Path.cwd().resolve()\n"
            "if not (repo_root / 'artifacts').exists():\n"
            "    repo_root = repo_root.parent\n"
            "artifacts = repo_root / 'artifacts'\n"
            "splits = load_splits()\n"
            "print('daniel_STAND_IN:', daniel.STAND_IN)\n"
            "print('hussain_evaluation_STAND_IN:', hussain.EVALUATION_STAND_IN)\n"
            "print('hussain_analysis_STAND_IN:', hussain.ANALYSIS_STAND_IN)\n"
            "print('hussain_metrics_STAND_IN:', hussain.METRICS_STAND_IN)\n"
            "print('hussain_legacy_conv_STAND_IN:', hussain.CONV_BRANCH_STAND_IN)\n"
            "print('split_fingerprint:', splits.fingerprint)"
        ),
        code(
            "if RERUN:\n"
            "    from piano.zoey.svr_search import run_svr_search, run_boundary_extension\n"
            "    from piano.zoey.lr_sweep import run_lr_sweep\n"
            "    from piano.zoey.oof_compare import run_oof_comparison\n"
            "    from piano.zoey.final_fit import fit_final\n"
            "    run_svr_search()\n"
            "    run_boundary_extension()\n"
            "    run_lr_sweep()\n"
            "    run_oof_comparison()\n"
            "    fit_final()"
        ),
        markdown("## Skill correlations"),
        code(
            "from piano.daniel.data import load_clean\n"
            "from piano.zoey.data_access import fold_features\n"
            "from piano.zoey.diagnostics import skill_correlation_summary\n"
            "df, splits = load_clean(), load_splits()\n"
            "train_df = df[df.row_id.isin(fold_features(df, splits, 0).train_ids)]\n"
            "skill_correlation_summary(train_df)"
        ),
        markdown("## RBF/linear SVR search"),
        code(
            "svr_table = pd.read_csv(artifacts / 'zoey' / 'svr_cv_results.csv')\n"
            "display(svr_table.sort_values('cv_rmse_mean').head(10))\n"
            "from IPython.display import Image\n"
            "display(Image(filename=str(artifacts / 'zoey' / 'svr_heatmap.png')))"
        ),
        markdown("## CNN architecture"),
        code(
            "print('''Tabular branch: Linear -> ReLU -> Dropout stacks\n"
            "Skill branch: ConvBranch (1D convolution, ReLU, flatten, Linear, ReLU, Dropout)\n"
            "Combination: concatenate -> Linear -> ReLU -> Linear -> Sigmoid''')"
        ),
        markdown("## CNN learning-rate tuning"),
        code(
            "lr_table = pd.read_csv(artifacts / 'zoey' / 'cnn_lr_cv_results.csv')\n"
            "display(lr_table)\n"
            "display(Image(filename=str(artifacts / 'zoey' / 'cnn_curves.png')))"
        ),
        markdown("## OOF comparison"),
        code(
            "oof = pd.read_csv(artifacts / 'zoey' / 'oof_comparison.csv')\n"
            "display(oof)\n"
            "print((artifacts / 'zoey' / 'oof_comparison.md').read_text(encoding='utf-8'))"
        ),
        markdown("## Final-fit manifest"),
        code(
            "manifest = json.loads((artifacts / 'zoey' / 'models' / 'manifest.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps(manifest, indent=2))"
        ),
    ]
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    }
    nb["nbformat"] = 4
    nb["nbformat_minor"] = 5
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print(NOTEBOOK)


if __name__ == "__main__":
    main()
