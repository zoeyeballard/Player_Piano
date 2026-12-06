from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks" / "submission"
ARTIFACTS = ROOT / "artifacts"
EXPECTED_LOCK_SHA256 = "B0EB34EEE50E9DF5E7C49E60A327ECBF47D8FDADFD006C754BA7040835131955"


class TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self.rows: list[list[str]] | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in {"th", "td"} and self.row is not None:
            self.cell = []

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"th", "td"} and self.cell is not None and self.row is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None and self.rows is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.rows is not None:
            self.tables.append(self.rows)
            self.rows = None


def load_notebook(name: str) -> dict[str, Any]:
    path = NOTEBOOK_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def code_cells(notebook: dict[str, Any]) -> list[tuple[int, str]]:
    return [
        (index, "".join(cell.get("source", [])))
        for index, cell in enumerate(notebook["cells"])
        if cell.get("cell_type") == "code"
    ]


def output_text(notebook: dict[str, Any]) -> str:
    parts: list[str] = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                parts.append(f"{output.get('ename')}: {output.get('evalue')}")
            if "text" in output:
                parts.append("".join(output["text"]))
            data = output.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
    return "\n".join(parts)


def tables(notebook: dict[str, Any]) -> list[list[dict[str, str]]]:
    result: list[list[dict[str, str]]] = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            html = output.get("data", {}).get("text/html")
            if not html:
                continue
            parser = TableParser()
            parser.feed("".join(html))
            for rows in parser.tables:
                if not rows:
                    continue
                headers = rows[0]
                if headers and headers[0] == "":
                    headers = headers[1:]
                    rows = [row[1:] for row in rows[1:]]
                if not headers or any(not header for header in headers):
                    continue
                result.append([
                    dict(zip(headers, row))
                    for row in rows
                    if len(row) == len(headers)
                ])
    return result


def find_table(
    notebook: dict[str, Any], required: set[str]
) -> list[dict[str, str]]:
    for table in tables(notebook):
        if table and required.issubset(table[0].keys()):
            return table
    raise ValueError(f"No executed output table has columns {sorted(required)}")


def literal_assignment(notebook: dict[str, Any], name: str) -> Any:
    for _, source in code_cells(notebook):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                return ast.literal_eval(node.value)
    raise ValueError(f"Notebook does not define literal assignment {name}")


def frozen_assignment(notebook: dict[str, Any]) -> dict[str, Any]:
    for _, source in code_cells(notebook):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(target, ast.Name) and target.id == "FROZEN" for target in node.targets):
                continue
            if not isinstance(node.value, ast.Dict):
                break
            values: dict[str, Any] = {}
            for key_node, value_node in zip(node.value.keys, node.value.values):
                key = ast.literal_eval(key_node)
                if key != "split_fingerprint":
                    values[key] = ast.literal_eval(value_node)
            return values
    raise ValueError("Notebook 03 does not define a literal FROZEN configuration")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if "" in row and "model" not in row:
            row["model"] = row.pop("")
    return rows


def markdown_numbers(notebook: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") == "markdown":
            found.extend(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?", "".join(cell["source"])))
    return found


def check(
    checks: list[tuple[str, str, str, str]],
    label: str,
    actual: Any,
    expected: Any,
    tolerance: float | None = None,
) -> None:
    if tolerance is None:
        passed = actual == expected
        detail = f"{actual} == {expected}"
    else:
        passed = within_tolerance(actual, expected, tolerance)
        detail = (
            f"{actual} vs {expected}; tolerance {tolerance:g}"
        )
    checks.append((label, "PASS" if passed else "FAIL", detail, ""))


def within_tolerance(actual: Any, expected: Any, tolerance: float) -> bool:
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            within_tolerance(actual[key], expected[key], tolerance) for key in actual
        )
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            within_tolerance(left, right, tolerance)
            for left, right in zip(actual, expected)
        )
    try:
        actual_number = float(actual)
        expected_number = float(expected)
    except (TypeError, ValueError):
        return actual == expected
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    return abs(actual_number - expected_number) <= tolerance


def main() -> int:
    names = [
        "01_data_splits_and_signal_diagnostics.ipynb",
        "02_models_and_cv_tuning.ipynb",
        "03_final_evaluation.ipynb",
    ]
    notebooks = {name: load_notebook(name) for name in names}
    checks: list[tuple[str, str, str, str]] = []
    notes: list[str] = []

    for name, notebook in notebooks.items():
        errors = [
            output
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
            if output.get("output_type") == "error"
        ]
        code = code_cells(notebook)
        missing_counts = sum(
            cell.get("execution_count") is None
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        check(checks, f"{name}: execution errors", len(errors), 0)
        check(checks, f"{name}: missing execution counts", missing_counts, 0)
        has_cnn = any("CNN" in "".join(cell.get("source", [])).upper() for cell in notebook["cells"])
        check(checks, f"{name}: CNN references absent", has_cnn, False)
        imports_project_package = any(
            re.search(r"^\s*(?:from\s+piano\b|import\s+piano\b)", source, re.MULTILINE)
            for _, source in code
        )
        check(checks, f"{name}: no piano package import", imports_project_package, False)
        reads_artifacts = any(
            re.search(r"(?:^|[/\\])artifacts[/\\]", source, re.IGNORECASE)
            for _, source in code
        )
        check(checks, f"{name}: no artifact reads", reads_artifacts, False)

    first = notebooks[names[0]]
    second = notebooks[names[1]]
    final = notebooks[names[2]]
    first_text = output_text(first)
    split_match = re.search(
        r"Rows=(\d+);\s*pool=(\d+);\s*test=(\d+);\s*fingerprint=([0-9a-f]+)",
        first_text,
    )
    if not split_match:
        raise ValueError("Notebook 01 row-count and split-fingerprint output is missing")
    total_rows, pool_rows, test_rows = map(int, split_match.groups()[:3])
    fingerprint = split_match.group(4)
    split_artifact = json.loads((ARTIFACTS / "splits.json").read_text(encoding="utf-8"))
    check(checks, "Total rows", total_rows, 3000)
    check(checks, "Pool rows", pool_rows, 2400)
    check(checks, "Test rows", test_rows, 600)
    check(checks, "Split fingerprint vs splits.json", fingerprint, split_artifact["fingerprint"])

    verification_01 = find_table(first, {"quantity", "this_run", "reference", "pass"})
    for row in verification_01:
        check(
            checks,
            f"Notebook 01: {row['quantity']}",
            row["this_run"],
            row["reference"],
            float(row["tolerance"]) if row["tolerance"] else None,
        )

    selected_svr = json.loads((ARTIFACTS / "zoey" / "selected_svr.json").read_text(encoding="utf-8"))
    selected_mlp = json.loads((ARTIFACTS / "zoey" / "selected_mlp.json").read_text(encoding="utf-8"))
    manifest = json.loads((ARTIFACTS / "zoey" / "models" / "manifest.json").read_text(encoding="utf-8"))
    configured_rbf = literal_assignment(second, "SELECTED_RBF")
    configured_linear = literal_assignment(second, "SELECTED_LINEAR")
    configured_mlp = literal_assignment(second, "SELECTED_MLP")
    check(checks, "RBF SVR selected hyperparameters", configured_rbf, {
        key: selected_svr["best_rbf"][key] for key in ("kernel", "C", "epsilon", "gamma")
    })
    check(checks, "Linear SVR selected hyperparameters", configured_linear, {
        key: selected_svr["best_linear"][key] for key in ("kernel", "C", "epsilon")
    })
    normalized_mlp = dict(configured_mlp)
    normalized_mlp["hidden"] = list(normalized_mlp["hidden"])
    expected_mlp = {key: selected_mlp[key] for key in normalized_mlp}
    check(checks, "MLP selected hyperparameters", normalized_mlp, expected_mlp, 1e-12)
    frozen = frozen_assignment(final)
    check(checks, "Notebook 03 RBF SVR settings", frozen["rbf_svr"], configured_rbf)
    check(checks, "Notebook 03 linear SVR settings", frozen["linear_svr"], configured_linear)
    frozen_mlp = dict(frozen["mlp"])
    frozen_mlp["hidden"] = list(frozen_mlp["hidden"])
    check(checks, "Notebook 03 MLP settings", frozen_mlp, expected_mlp, 1e-12)
    check(checks, "MLP seed list vs manifest", manifest["seeds"], [0, 1, 2, 3, 4])

    neural_rows = {row["model"]: row for row in read_csv(ARTIFACTS / "zoey" / "neural_comparison.csv")}
    cv_verification = find_table(second, {"quantity", "this_run", "reference_full_run", "result"})
    cv_reference = {
        "RBF SVR CV RMSE": float(neural_rows["rbf_svr"]["rmse_mean"]),
        "MLP CV RMSE": float(neural_rows["mlp"]["rmse_mean"]),
        "MLP seed SD": float(neural_rows["mlp"]["seed_rmse_sd"]),
    }
    for row in cv_verification:
        expected = cv_reference[row["quantity"]]
        check(checks, f"Notebook 02 vs neural_comparison.csv: {row['quantity']}",
              row["this_run"], expected, 1e-4)
        check(checks, f"Notebook 02 reference value: {row['quantity']}",
              row["reference_full_run"], expected, 1e-4)

    decision_text = (ARTIFACTS / "zoey" / "decision_outcome.md").read_text(encoding="utf-8")
    decision_output = output_text(second)
    check(checks, "Recorded neural designation in decision_outcome.md",
          "Path A: MLP is designated." in decision_text, True)
    check(checks, "Notebook 02 reports MLP designation",
          "'designated_neural_model': 'MLP'" in decision_output, True)
    check(checks, "Notebook 02 decision fingerprint", fingerprint in decision_output, True)
    notes.append(
        "The historical decision artifact compares MLP with CNN. The notebook set intentionally "
        "contains no CNN per the user's instruction, so the CNN-dependent decision rule is not "
        "recomputed here; only the recorded MLP designation and its split provenance are checked."
    )

    oof_bootstrap = find_table(second, {"seed", "diff", "lo", "hi", "excludes_zero"})
    bootstrap_reference = [
        row for row in read_csv(ARTIFACTS / "zoey" / "neural_bootstrap.csv")
        if row["comparison"] == "MLP - RBF SVR (positive favors RBF)"
    ]
    bootstrap_by_seed = {int(row["seed"]): row for row in oof_bootstrap}
    for reference in bootstrap_reference:
        seed = int(reference["seed"])
        observed = bootstrap_by_seed[seed]
        check(checks, f"OOF bootstrap seed {seed}: signed difference",
              -float(observed["diff"]), reference["diff"], 1e-4)
        check(checks, f"OOF bootstrap seed {seed}: lower bound",
              -float(observed["hi"]), reference["lo"], 1e-4)
        check(checks, f"OOF bootstrap seed {seed}: upper bound",
              -float(observed["lo"]), reference["hi"], 1e-4)

    final_test_reference = {
        row["model"]: row for row in read_csv(ARTIFACTS / "hussain" / "final_test" / "final_test_results.csv")
    }
    model_aliases = {
        "Training-pool mean": "Baseline",
        "RBF SVR": "RBF SVR",
        "Linear SVR": "Linear SVR",
        "MLP mean": "MLP Mean",
    }
    final_verification = find_table(final, {"model", "metric", "this_run", "reference_full_run", "result"})
    for row in final_verification:
        reference = final_test_reference[model_aliases[row["model"]]]
        expected = float(reference[row["metric"]])
        check(checks, f"Final test {row['model']} {row['metric']}",
              row["this_run"], expected, 1e-6)
        check(checks, f"Final test embedded reference {row['model']} {row['metric']}",
              row["reference_full_run"], expected, 1e-6)
        check(checks, f"Final test emitted result {row['model']} {row['metric']}",
              row["result"], "PASS")

    mlp_seed_table = find_table(final, {"seed", "rmse", "mae", "r2"})
    mlp_seed_reference = read_csv(ARTIFACTS / "hussain" / "final_test" / "mlp_results.csv")
    mlp_by_seed = {int(row["seed"]): row for row in mlp_seed_table}
    for reference in mlp_seed_reference:
        seed = int(reference["seed_index"])
        for metric in ("rmse", "mae", "r2"):
            check(checks, f"Final MLP seed {seed} {metric}",
                  mlp_by_seed[seed][metric], reference[metric], 1e-6)

    final_bootstrap = find_table(final, {"comparison", "seed", "diff", "lo", "hi", "excludes_zero"})
    final_bootstrap_reference = read_csv(
        ARTIFACTS / "hussain" / "final_test" / "bootstrap_results.csv"
    )
    final_bootstrap_by_seed = {int(row["seed"]): row for row in final_bootstrap}
    for reference in final_bootstrap_reference:
        seed = int(reference["seed_index"])
        observed = final_bootstrap_by_seed[seed]
        for column in ("diff", "lo", "hi"):
            check(checks, f"Final bootstrap seed {seed} {column}",
                  observed[column], reference[column], 1e-4)
        check(checks, f"Final bootstrap seed {seed} excludes zero",
              observed["excludes_zero"], reference["excludes_zero"])

    lock_hash = hashlib.sha256((ARTIFACTS / "TEST_USED.lock").read_bytes()).hexdigest().upper()
    check(checks, "TEST_USED.lock hash vs Phase 0", lock_hash, EXPECTED_LOCK_SHA256)
    test_reads_outside_03: list[str] = []
    for name in names[:2]:
        for cell_index, source in code_cells(notebooks[name]):
            if re.search(r"rows_by_id\s*\(\s*df\s*,\s*(?:test_ids|splits\s*\[\s*['\"]test_idx)", source):
                test_reads_outside_03.append(f"{name} cell {cell_index}")
    check(checks, "No test-row extraction in notebooks 01/02",
          test_reads_outside_03, [])

    number_findings = {
        names[0]: markdown_numbers(first),
        names[1]: markdown_numbers(second),
        names[2]: markdown_numbers(final),
    }
    allowed = {
        names[0]: {"01"},
        names[1]: {"01", "02"},
        names[2]: {"01", "03", "80%", "600"},
    }
    unexpected_numbers = {
        name: sorted(set(values) - allowed[name])
        for name, values in number_findings.items()
        if set(values) - allowed[name]
    }
    check(checks, "Markdown numeric literals have computed support",
          unexpected_numbers, {})
    notes.append(
        "Markdown contains only notebook section numbers and, in notebook 03, the 80%/600-row "
        "split description; the latter agree with the computed 2400/600 split."
    )

    report_path = ROOT / "report_numbers.json"
    report_numbers = json.loads(report_path.read_text(encoding="utf-8"))
    expected_report_sections = {"notebook_01", "notebook_02", "notebook_03"}
    check(checks, "Structured report-number sections",
          set(report_numbers), expected_report_sections)
    missing_metadata = []
    for notebook_key, sections in report_numbers.items():
        for section_name, quantities in sections.items():
            for quantity, record in quantities.items():
                if not {"value", "split_label", "source_cell"}.issubset(record):
                    missing_metadata.append(f"{notebook_key}.{section_name}.{quantity}")
    check(checks, "Every report number has split and source metadata",
          missing_metadata, [])
    notebook_lookup = {
        "notebook_01": first,
        "notebook_02": second,
        "notebook_03": final,
    }
    for notebook_key, notebook in notebook_lookup.items():
        persists_numbers = any(
            "write_report_numbers(" in source for _, source in code_cells(notebook)
        )
        check(checks, f"{notebook_key}: notebook source persists report numbers",
              persists_numbers, True)

    cv_report = report_numbers["notebook_02"]["cross_validation"]
    cv_report_reference = {
        "cv_fold_summary.Training-pool mean.rmse_mean":
            float(selected_svr["mean_predictor"]["cv_rmse_mean"]),
        "cv_fold_summary.RBF SVR.rmse_mean":
            float(neural_rows["rbf_svr"]["rmse_mean"]),
        "cv_fold_summary.Linear SVR.rmse_mean":
            float(neural_rows["linear_svr"]["rmse_mean"]),
        "cv_fold_summary.MLP.rmse_mean":
            float(neural_rows["mlp"]["rmse_mean"]),
    }
    for quantity, expected in cv_report_reference.items():
        check(checks, f"Report numbers CV reference: {quantity}",
              cv_report[quantity]["value"], expected, 1e-4)

    final_report = report_numbers["notebook_03"]["final_test_metrics"]
    for notebook_model, artifact_model in model_aliases.items():
        report_model = {
            "Training-pool mean": "Baseline",
            "MLP mean": "MLP Mean",
        }.get(notebook_model, notebook_model)
        reference = final_test_reference[artifact_model]
        for metric in ("rmse", "mae", "r2"):
            quantity = f"{report_model}.{metric}"
            check(checks, f"Report numbers final test: {quantity}",
                  final_report[quantity]["value"], float(reference[metric]), 1e-6)

    timing_lines = []
    for name, notebook in notebooks.items():
        match = re.search(r"Notebook 0[123] elapsed seconds:\s*([0-9.]+)", output_text(notebook))
        if match:
            timing_lines.append(f"| {name} | {float(match.group(1)):.2f} |")
        else:
            checks.append((f"{name}: recorded runtime", "FAIL", "elapsed-time output missing", ""))

    failures = [row for row in checks if row[1] == "FAIL"]
    lines = [
        "# Notebook Verification",
        "",
        "Offline verification of the currently executed submission notebooks. This script reads "
        "saved notebook outputs and repository references; it does not execute notebooks or read "
        "test rows.",
        "",
        f"- Split fingerprint: `{fingerprint}`",
        f"- Dataset/pool/test rows: {total_rows} / {pool_rows} / {test_rows}",
        f"- `TEST_USED.lock` SHA-256: `{lock_hash}`",
        "- CNN: excluded from all submission notebooks per the user's instruction.",
        "",
        "## Notebook runtimes",
        "",
        "| Notebook | Seconds |",
        "|---|---:|",
        *timing_lines,
        "",
        "## Verification results",
        "",
        "| Check | Result | Evidence |",
        "|---|---|---|",
    ]
    for label, status, detail, _ in checks:
        lines.append(f"| {label} | **{status}** | {detail.replace('|', '\\|')} |")
    lines.extend(["", "## Scope notes", ""])
    lines.extend(f"- {note}" for note in notes)
    lines.extend([
        "- CNN rows in repository artifacts are intentionally not compared. The registered "
        "decision's CNN-dependent rule is not recomputed in these no-CNN notebooks.",
        "- Notebooks 01 and 02 were rerun in FAST mode and now persist structured report numbers. "
        "Notebook 03's source contains the same writer, but it was not rerun; its report section "
        "was exported offline from its saved outputs and matching repository references to avoid "
        "another held-out-set evaluation.",
        "",
        f"**Overall:** {'FAIL' if failures else 'PASS'} ({len(failures)} failed checks out of {len(checks)}).",
        "",
    ])
    output_path = ROOT / "NOTEBOOK_VERIFICATION.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_path.relative_to(ROOT)}")
    print(f"Overall: {'FAIL' if failures else 'PASS'} ({len(failures)} failed checks out of {len(checks)})")
    if failures:
        for label, _, detail, _ in failures:
            print(f"FAIL: {label}: {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
