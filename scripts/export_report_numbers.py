import json
from pathlib import Path
from typing import Any

from verify_notebooks import ROOT


REPORT_PATH = ROOT / "report_numbers.json"
MARKDOWN_PATH = ROOT / "REPORT_NUMBERS.md"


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
        "The test set was scored in the main run and re-scored in reproductions; it was never used "
        "for model selection.",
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
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Run all submission notebooks before exporting numbers: {REPORT_PATH}")
    report_numbers = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    expected_sections = {"notebook_01", "notebook_02", "notebook_03"}
    if set(report_numbers) != expected_sections:
        raise ValueError(
            "Expected report numbers written by all three executed notebooks; "
            f"found {sorted(report_numbers)}."
        )
    MARKDOWN_PATH.write_text(render_markdown(report_numbers), encoding="utf-8")
    print(f"Rendered {MARKDOWN_PATH.relative_to(ROOT)} from executed {REPORT_PATH.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
