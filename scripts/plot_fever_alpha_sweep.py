"""Plot achieved FDR / abstention / coverage versus the target alpha for the
multi-seed FEVER eval.  Reads `metrics_summary.json` produced by
`run_fever_eval.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--methods", nargs="+", default=["bh", "by", "adaptive"])
    args = parser.parse_args()

    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    rows = data.get("alpha_sweep", [])
    by_method: dict = {}
    for row in rows:
        m = row["method"]
        if m not in args.methods:
            continue
        by_method.setdefault(m, []).append(row)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    titles = ["Achieved FDR vs target", "Abstention rate", "Coverage of supported"]
    field_pairs = [("fdr_mean", "fdr_std"), ("abstention_rate_mean", "abstention_rate_std"), ("coverage_mean", "coverage_std")]
    colors = {"bh": "#1f77b4", "by": "#2ca02c", "adaptive": "#d62728"}

    for ax, title, (fmean, fstd) in zip(axes, titles, field_pairs):
        for method, points in by_method.items():
            points = sorted(points, key=lambda r: r["alpha"])
            xs = np.array([p["alpha"] for p in points])
            ys = np.array([p[fmean] for p in points])
            stds = np.array([p.get(fstd, 0.0) for p in points])
            ax.plot(xs, ys, marker="o", label=method.upper(), color=colors.get(method, None), lw=2)
            ax.fill_between(xs, ys - stds, ys + stds, alpha=0.2, color=colors.get(method, None))
        if title.startswith("Achieved FDR"):
            ax.plot([0, 0.25], [0, 0.25], "k--", lw=1, label="y = alpha")
            ax.set_ylabel("Achieved FDR")
        elif title.startswith("Abstention"):
            ax.set_ylabel("Abstention rate")
        else:
            ax.set_ylabel("Coverage of supported")
        ax.set_xlabel("Target alpha")
        ax.set_title(title)
        ax.set_xlim(0, 0.25)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
