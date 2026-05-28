from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate result-driven figures from CiteGuard metrics.")
    parser.add_argument("--results", required=True, help="Path to metrics.json or alpha_sweep.json")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    data = read_json(args.results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "citeguard" in data or "baselines" in data:
        plot_main_results(data, out_dir)
        plot_coherence_proxy(data, out_dir)
    if "alpha_sweep" in data:
        plot_alpha_sweep(data, out_dir)
    else:
        alpha_path = Path(args.results).parent / "alpha_sweep.json"
        if alpha_path.exists():
            plot_alpha_sweep(read_json(alpha_path), out_dir)
    print(f"Wrote figures to {out_dir}")


def plot_main_results(data: Dict, out_dir: Path) -> None:
    rows = []
    for section in ["baselines", "citeguard"]:
        for name, metrics in data.get(section, {}).items():
            rows.append((name, float(metrics.get("fdr", 0.0)), section))
    if not rows:
        return
    rows.sort(key=lambda item: item[1], reverse=True)
    names = [r[0] for r in rows]
    fdr = [r[1] for r in rows]
    colors = ["#1f77b4" if r[2] == "citeguard" else "#b0b0b0" for r in rows]

    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(rows))))
    y = np.arange(len(rows))
    ax.barh(y, fdr, color=colors)
    ax.axvline(float(data.get("alpha", 0.10)), color="#d62728", linestyle="--", label="target alpha")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("False Discovery Rate")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir / "fig_main_results")


def plot_alpha_sweep(data: Dict, out_dir: Path) -> None:
    rows = data.get("alpha_sweep", [])
    if not rows:
        return
    methods = sorted({row["method"] for row in rows})
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    alphas = sorted({float(row["alpha"]) for row in rows})
    ax.plot(alphas, alphas, "k--", alpha=0.6, label="target")
    for method in methods:
        method_rows = sorted([row for row in rows if row["method"] == method], key=lambda r: float(r["alpha"]))
        ax.plot([float(r["alpha"]) for r in method_rows], [float(r["fdr"]) for r in method_rows], marker="o", label=method)
    ax.set_xlabel("Target FDR Level")
    ax.set_ylabel("Achieved FDR")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir / "fig_alpha")


def plot_coherence_proxy(data: Dict, out_dir: Path) -> None:
    rows = []
    for name, metrics in data.get("citeguard", {}).items():
        rows.append((name, 1.0 - float(metrics.get("fdr", 0.0)), float(metrics.get("answer_level_coverage", 0.0))))
    if not rows:
        return
    names = [r[0] for r in rows]
    x = np.arange(len(rows))
    width = 0.35
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.bar(x - width / 2, [r[1] for r in rows], width, label="faithfulness")
    ax.bar(x + width / 2, [r[2] for r in rows], width, label="answer coverage")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir / "fig_coherence")


def _save(fig, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
