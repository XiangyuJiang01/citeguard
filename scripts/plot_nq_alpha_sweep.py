"""Plot achieved FDR vs target alpha for the NQ reproduction.

Reads metrics_summary.json from run_nq_eval.py and saves a 1x3 panel:
  (a) achieved FDR vs alpha for BH / BY / Adaptive
  (b) abstention rate vs alpha
  (c) per-claim coverage vs alpha
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


METHOD_STYLE = {
    "bh": {"color": "tab:blue", "marker": "o", "label": "BH"},
    "by": {"color": "tab:orange", "marker": "s", "label": "BY"},
    "adaptive": {"color": "tab:green", "marker": "^", "label": "Adaptive"},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, help="metrics_summary.json from run_nq_eval.py")
    parser.add_argument("--out", required=True, help="Output PNG path")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    rows = data.get("alpha_sweep", [])
    by_method = {m: [r for r in rows if r["method"] == m] for m in METHOD_STYLE}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for m, recs in by_method.items():
        recs = sorted(recs, key=lambda r: r["alpha"])
        if not recs:
            continue
        alphas = [r["alpha"] for r in recs]
        fdr = [r["fdr_mean"] for r in recs]
        fdr_std = [r.get("fdr_std", 0.0) for r in recs]
        abst = [r["abstention_rate_mean"] for r in recs]
        cov = [r["coverage_mean"] for r in recs]
        style = METHOD_STYLE[m]
        axes[0].errorbar(alphas, fdr, yerr=fdr_std, **{k: v for k, v in style.items() if k != "label"}, label=style["label"], capsize=3, lw=1.5)
        axes[1].plot(alphas, abst, **{k: v for k, v in style.items() if k != "label"}, label=style["label"], lw=1.5)
        axes[2].plot(alphas, cov, **{k: v for k, v in style.items() if k != "label"}, label=style["label"], lw=1.5)

    axes[0].plot([0, 0.25], [0, 0.25], "k--", lw=1, alpha=0.6, label=r"FDR $= \alpha$")
    axes[0].set_xlabel(r"Target $\alpha$")
    axes[0].set_ylabel(r"Achieved FDR ($\widehat{\mathrm{FDR}}$)")
    axes[0].set_title("FDR control: BH/BY at or below diagonal")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel(r"Target $\alpha$")
    axes[1].set_ylabel("Abstention rate")
    axes[1].set_title("Abstention vs alpha")
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(alpha=0.3)

    axes[2].set_xlabel(r"Target $\alpha$")
    axes[2].set_ylabel("Coverage of supported claims")
    axes[2].set_title("Coverage vs alpha")
    axes[2].legend(loc="lower right", fontsize=9)
    axes[2].grid(alpha=0.3)

    fig.suptitle(args.title or "NQ alpha sweep (DeBERTa-v3-large NLI scorer)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
