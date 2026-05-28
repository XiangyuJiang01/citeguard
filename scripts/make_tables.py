from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import read_json


FIELDS = ["method", "citation_precision", "fdr", "abstention_rate", "coverage", "per_answer_fdr", "answer_level_coverage", "em_at_acc"]


def flatten_metrics(metrics: Dict) -> List[Dict]:
    rows: List[Dict] = []
    for section in ["baselines", "citeguard"]:
        for name, values in metrics.get(section, {}).items():
            row = {"section": section, "method": name}
            row.update(values)
            rows.append(row)
    for row in metrics.get("alpha_sweep", []):
        copy = {"section": "alpha_sweep"}
        copy.update(row)
        rows.append(copy)
    return rows


def write_csv(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["section"] + FIELDS + ["alpha", "mode", "dataset", "accepted", "false_discoveries", "total_claims"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["Method", "Cit.P", "FDR", "Abstain", "Cov.", "EM@Acc"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("method", "")),
                    _fmt_pct(row.get("citation_precision")),
                    _fmt(row.get("fdr")),
                    _fmt_pct(row.get("abstention_rate")),
                    _fmt_pct(row.get("coverage")),
                    _fmt_pct(row.get("em_at_acc")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(path: Path, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & Cit.P $\\uparrow$ & FDR $\\downarrow$ & Abstain $\\downarrow$ & Cov. $\\uparrow$ \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row.get('method', '')} & {_fmt_pct(row.get('citation_precision'))} & {_fmt(row.get('fdr'))} & {_fmt_pct(row.get('abstention_rate'))} & {_fmt_pct(row.get('coverage'))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _fmt(value) -> str:
    if value is None:
        return "--"
    return f"{float(value):.3f}"


def _fmt_pct(value) -> str:
    if value is None:
        return "--"
    return f"{100 * float(value):.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSV, Markdown, and LaTeX tables from metrics.json.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    metrics = read_json(args.results)
    rows = flatten_metrics(metrics)
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "metrics_table.csv", rows)
    write_markdown(out_dir / "metrics_table.md", rows)
    write_latex(out_dir / "metrics_table.tex", rows)
    print(f"Wrote tables to {out_dir}")


if __name__ == "__main__":
    main()
