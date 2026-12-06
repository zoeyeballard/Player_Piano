from __future__ import annotations

import ast
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from verify_notebooks import ROOT, output_text, load_notebook


ARTIFACTS = ROOT / "artifacts"
REPORT_PATH = ROOT / "report_numbers.json"
MARKDOWN_PATH = ROOT / "REPORT_NUMBERS.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if "" in row and "model" not in row:
            row["model"] = row.pop("")
    return rows


def report_section(
    split_label: str, values: Any, source_cell: int
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}

    def flatten(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                flatten(f"{prefix}.{key}" if prefix else str(key), item)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                flatten(f"{prefix}[{index}]", item)
        else:
            result[prefix] = {
                "value": value,
                "split_label": split_label,
                "source_cell": source_cell,
            }

    flatten("", values)
    return result


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return format(value, ".12g")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def render_markdown(report_numbers: dict[str, Any]) -> str:
    lines = [
        "# Report Numbers",
        "",
        "Authoritative numeric source for the report. Copy values from this file, not by hand "
        "from notebook outputs. Each row records its split label and source notebook cell.",
        "",
        "The current submission intentionally excludes CNN results. Legacy CNN artifacts remain "
        "in `artifacts/` for provenance and are not part of these report tables.",
        "",
        "The held-out set was accessed in repeated troubleshooting runs while aligning CPU thread "
        "settings. Its results are frozen-reference checks, not a fresh one-shot evaluation.",
        "",
    ]
    for notebook_key, sections in report_numbers.items():
        lines.extend([f"## {notebook_key.replace('_', ' ').title()}", ""])
        for section_name, quantities in sections.items():
            lines.extend([
                f"### {section_name.replace('_', ' ').title()}",
                "",
                "| Quantity | Value | Split label | Source cell |",
                "|---|---|---|---:|",
            ])
            for quantity, record in quantities.items():
                value = format_value(record["value"]).replace("|", "\\|")
                split_label = str(record["split_label"]).replace("|", "\\|")
                lines.append(
                    f"| {quantity} | {value} | {split_label} | {record['source_cell']} |"
                )
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    notebook = load_notebook("03_final_evaluation.ipynb")
    splits = json.loads((ARTIFACTS / "splits.json").read_text(encoding="utf-8"))
    selected_svr = json.loads((ARTIFACTS / "zoey" / "selected_svr.json").read_text(encoding="utf-8"))
    selected_mlp = json.loads((ARTIFACTS / "zoey" / "selected_mlp.json").read_text(encoding="utf-8"))
    mlp_rows = read_csv(ARTIFACTS / "hussain" / "final_test" / "mlp_results.csv")
    final_rows = read_csv(ARTIFACTS / "hussain" / "final_test" / "final_test_results.csv")
    bootstrap_rows = read_csv(ARTIFACTS / "hussain" / "final_test" / "bootstrap_results.csv")
    final_metrics = {
        row["model"]: {metric: float(row[metric]) for metric in ("rmse", "mae", "r2")}
        for row in final_rows
        if row["model"] in {"Baseline", "RBF SVR", "Linear SVR", "MLP Mean"}
    }
    predictions_match = re.search(
        r"RBF prediction range and spread \[TEST\]:\s*(\{[^\n]+\})",
        output_text(notebook),
    )
    if not predictions_match:
        raise ValueError("Saved Notebook 03 prediction summary is missing")
    prediction_summary = ast.literal_eval(predictions_match.group(1))

    existing = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    existing["notebook_03"] = {
        "dataset_and_split": report_section(
            "full dataset and fixed split; pool=2400, held-out test=600",
            {
                "rows": splits["n_rows"],
                "pool_rows": splits["n_rows"] - len(splits["test_idx"]),
                "test_rows": len(splits["test_idx"]),
                "seed": splits["seed"],
                "fingerprint": splits["fingerprint"],
            },
            17,
        ),
        "selected_models": report_section(
            "frozen settings; CNN excluded from current submission",
            {
                "RBF_SVR": selected_svr["best_rbf"],
                "Linear_SVR": selected_svr["best_linear"],
                "MLP": {key: value for key, value in selected_mlp.items()
                        if key in {"lr", "weight_decay", "batch_size", "epochs", "hidden", "dropout"}},
                "CNN_status": "excluded from current submission per project scope",
            },
            7,
        ),
        "final_test_metrics": report_section(
            "TEST, 600 rows; frozen result, repeated during troubleshooting",
            final_metrics,
            17,
        ),
        "final_mlp_seed_metrics": report_section(
            "TEST, 600 rows; frozen result, repeated during troubleshooting",
            {
                f"seed_{row['seed_index']}": {
                    metric: float(row[metric]) for metric in ("rmse", "mae", "r2")
                }
                for row in mlp_rows
            },
            11,
        ),
        "final_test_bootstrap": report_section(
            "TEST, paired RBF-SVR minus MLP per seed",
            {
                f"seed_{row['seed_index']}": {
                    "diff": float(row["diff"]),
                    "lo": float(row["lo"]),
                    "hi": float(row["hi"]),
                    "excludes_zero": row["excludes_zero"].lower() == "true",
                }
                for row in bootstrap_rows
            },
            13,
        ),
        "prediction_summary": report_section(
            "TEST, RBF SVR residual diagnostics",
            prediction_summary,
            15,
        ),
    }
    REPORT_PATH.write_text(
        json.dumps(existing, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    MARKDOWN_PATH.write_text(render_markdown(existing), encoding="utf-8")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")
    print(f"Notebook 03 source cell 17 numbers exported from frozen repository references.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
