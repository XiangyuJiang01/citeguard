"""Parameter sweep over avalanche knobs at fixed alpha=0.10.

For each (p_avalanche, mu_avalanche, corruption_fraction) cell, run the same
synthetic Monte Carlo as `run_synthetic_validation.py`, then report the BH and
BY per-answer FDR.  We rank cells by their L2 distance from the paper's
reported numbers (BH=0.218, BY=0.112 at alpha=0.10 from app:avalanche), so we
can locate the synthetic counterpart of the real-data finding.

Outputs:
    avalanche_sweep.json     full grid
    fig_avalanche_sweep.png  heatmaps of BH/BY FDR vs (p, mu) at the best frac
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.conformal import conformal_p_values
from citeguard.fdr import adaptive_fdr_select, fdr_select


# Paper anchor (app:avalanche, alpha=0.10): BH 0.218, BY 0.112, Adaptive 0.108.
PAPER_BH = 0.218
PAPER_BY = 0.112


def gen_avalanche(rng, n_cal, m, pi0, mu0, mu1, p_avalanche, mu_avalanche, corruption_fraction):
    cal = rng.normal(mu0, 1.0, size=n_cal)
    if rng.uniform() < p_avalanche:
        k = max(1, int(np.ceil(corruption_fraction * m)))
        test = np.empty(m, dtype=float)
        labels = np.zeros(m, dtype=bool)
        test[:k] = rng.normal(mu_avalanche, 1.0, size=k)
        if k < m:
            is_null = rng.uniform(size=m - k) < pi0
            test[k:] = np.where(
                is_null,
                rng.normal(mu0, 1.0, size=m - k),
                rng.normal(mu1, 1.0, size=m - k),
            )
            labels[k:] = ~is_null
    else:
        is_null = rng.uniform(size=m) < pi0
        test = np.where(is_null, rng.normal(mu0, 1.0, size=m), rng.normal(mu1, 1.0, size=m))
        labels = ~is_null
    return cal, test, labels


def run_cell(p, mu, frac, *, n_trials, n_cal, m_test, pi0, mu0, mu1, alpha, lead_quantile, seed):
    rng = np.random.default_rng(seed)
    bh_fdps, by_fdps, ad_fdps = [], [], []
    bh_powers, by_powers, ad_powers = [], [], []

    for _ in range(n_trials):
        cal, test, labels = gen_avalanche(
            rng,
            n_cal=n_cal,
            m=m_test,
            pi0=pi0,
            mu0=mu0,
            mu1=mu1,
            p_avalanche=p,
            mu_avalanche=mu,
            corruption_fraction=frac,
        )
        p_values = conformal_p_values(test.tolist(), cal.tolist())
        lead = float(np.quantile(cal, lead_quantile))

        for store_fdp, store_pow, method in [
            (bh_fdps, bh_powers, "bh"),
            (by_fdps, by_powers, "by"),
            (ad_fdps, ad_powers, "adaptive"),
        ]:
            if method == "adaptive":
                res = adaptive_fdr_select(p_values, alpha=alpha, scores=test.tolist(), lead_threshold=lead, top2_gap=0.05)
            else:
                res = fdr_select(p_values, alpha=alpha, method=method)
            acc = np.asarray(res.accepted, dtype=bool)
            V = int(np.sum(acc & ~labels))
            R = int(np.sum(acc))
            TP = int(np.sum(acc & labels))
            P = int(np.sum(labels))
            store_fdp.append(V / max(1, R))
            store_pow.append(TP / max(1, P))

    return {
        "p_avalanche": p,
        "mu_avalanche": mu,
        "corruption_fraction": frac,
        "bh_fdr": float(np.mean(bh_fdps)),
        "by_fdr": float(np.mean(by_fdps)),
        "adaptive_fdr": float(np.mean(ad_fdps)),
        "bh_power": float(np.mean(bh_powers)),
        "by_power": float(np.mean(by_powers)),
        "adaptive_power": float(np.mean(ad_powers)),
        "n_trials": n_trials,
    }


def plot_heatmaps(results: List[Dict], frac_focus: float, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [r for r in results if abs(r["corruption_fraction"] - frac_focus) < 1e-9]
    p_values = sorted({r["p_avalanche"] for r in cells})
    mu_values = sorted({r["mu_avalanche"] for r in cells})
    bh_grid = np.full((len(mu_values), len(p_values)), np.nan)
    by_grid = np.full_like(bh_grid, np.nan)
    for r in cells:
        i = mu_values.index(r["mu_avalanche"])
        j = p_values.index(r["p_avalanche"])
        bh_grid[i, j] = r["bh_fdr"]
        by_grid[i, j] = r["by_fdr"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, grid, target, title in [
        (axes[0], bh_grid, PAPER_BH, "BH FDR (paper anchor 0.218)"),
        (axes[1], by_grid, PAPER_BY, "BY FDR (paper anchor 0.112)"),
    ]:
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(p_values)))
        ax.set_xticklabels([f"{v:.2f}" for v in p_values])
        ax.set_yticks(range(len(mu_values)))
        ax.set_yticklabels([f"{v:.2f}" for v in mu_values])
        ax.set_xlabel("p_avalanche")
        ax.set_ylabel("mu_avalanche")
        ax.set_title(title + f"\ncorruption_fraction={frac_focus}")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                if np.isnan(v):
                    continue
                close = abs(v - target) < 0.015
                ax.text(
                    j,
                    i,
                    f"{v:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if v > target else "black",
                    fontweight="bold" if close else "normal",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/synthetic_sweep")
    parser.add_argument("--n-trials", type=int, default=2000)
    parser.add_argument("--n-cal", type=int, default=2000)
    parser.add_argument("--m-test", type=int, default=20)
    parser.add_argument("--pi-0", type=float, default=0.30)
    parser.add_argument("--mu-0", type=float, default=0.0)
    parser.add_argument("--mu-1", type=float, default=2.5)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--lead-quantile", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p-grid", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30])
    parser.add_argument("--mu-grid", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    parser.add_argument("--frac-grid", type=float, nargs="+", default=[0.5, 0.7, 0.9, 1.0])
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(args.p_grid, args.mu_grid, args.frac_grid))
    print(f"Sweep: {len(grid)} cells x {args.n_trials} trials each")

    t0 = time.time()
    results: List[Dict] = []
    for k, (p, mu, frac) in enumerate(grid, 1):
        cell = run_cell(
            p=p,
            mu=mu,
            frac=frac,
            n_trials=args.n_trials,
            n_cal=args.n_cal,
            m_test=args.m_test,
            pi0=args.pi_0,
            mu0=args.mu_0,
            mu1=args.mu_1,
            alpha=args.alpha,
            lead_quantile=args.lead_quantile,
            seed=args.seed,
        )
        results.append(cell)
        if k % 10 == 0 or k == len(grid):
            print(
                "  [{k}/{n}] p={p:.2f} mu={mu:.2f} frac={frac:.2f} -> BH {bh:.3f} BY {by:.3f} ({elapsed:.0f}s)".format(
                    k=k,
                    n=len(grid),
                    p=p,
                    mu=mu,
                    frac=frac,
                    bh=cell["bh_fdr"],
                    by=cell["by_fdr"],
                    elapsed=time.time() - t0,
                )
            )

    for r in results:
        r["dist_paper"] = float(np.hypot(r["bh_fdr"] - PAPER_BH, r["by_fdr"] - PAPER_BY))
    results_sorted = sorted(results, key=lambda r: r["dist_paper"])
    print("\nTop 5 cells closest to paper anchor (BH=0.218, BY=0.112):")
    for r in results_sorted[:5]:
        print(
            "  p={p_avalanche:.2f} mu={mu_avalanche:.2f} frac={corruption_fraction:.2f} -> BH {bh_fdr:.3f} BY {by_fdr:.3f} dist={dist_paper:.3f}".format(
                **r
            )
        )

    best_frac = results_sorted[0]["corruption_fraction"]
    plot_heatmaps(results, frac_focus=best_frac, out_path=out / "fig_avalanche_sweep.png")

    json_path = out / "avalanche_sweep.json"
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "config": vars(args),
                "paper_anchor": {"bh": PAPER_BH, "by": PAPER_BY, "alpha": args.alpha},
                "results": results,
                "top5": results_sorted[:5],
                "best_frac_for_plot": best_frac,
            },
            fp,
            indent=2,
            sort_keys=True,
        )
    print(f"Wrote {json_path}")
    print(f"Heatmap: {out / 'fig_avalanche_sweep.png'}")


if __name__ == "__main__":
    main()
