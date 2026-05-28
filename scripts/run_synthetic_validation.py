"""Synthetic Monte Carlo validation of CiteGuard's conformal + BH/BY core.

Validates the algorithmic claims (Theorem 5.1, Section 5 avalanche analysis)
on synthetic data with KNOWN ground truth, where:
  - Calibration scores are drawn from N(mu_0, 1) (unsupported claims).
  - Test scores from a mixture:
      * Y=0 (unsupported) ~ N(mu_0, 1) with prior pi_0
      * Y=1 (supported)   ~ N(mu_1, 1) with prior 1 - pi_0

We run BH, BY, and the adaptive variant under five regimes:
  1. independent claims               (PRDS holds; BH should control FDR)
  2. weak positive correlation rho=0.2 (PRDS holds; BH still controls)
  3. moderate correlation     rho=0.5
  4. strong correlation       rho=0.85 (stress test of PRDS)
  5. avalanche: with prob p, all m_test claims become null with shifted mean
     (breaks exchangeability => null p-values are NOT super-uniform => BH fails;
     BY is more conservative, but no procedure has a finite-sample guarantee
     once exchangeability itself is violated.)

The pipeline mirrors the per-answer FDR setup in the paper: each Monte Carlo
trial corresponds to one "answer" with m_test claims, and we report:
  - per-answer FDR  := mean over trials of FDP_t
  - pooled FDR      := sum_t V_t / sum_t R_t (mirrors paper main estimator)
  - power           := mean over trials of TPR_t

Outputs a JSON summary and three PNG figures.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.conformal import conformal_p_values
from citeguard.fdr import adaptive_fdr_select, fdr_select


def _draw_test(rng: np.random.Generator, m: int, pi0: float, mu0: float, mu1: float) -> Tuple[np.ndarray, np.ndarray]:
    """Standard iid mixture: pi0 nulls + (1-pi0) supported."""
    is_null = rng.uniform(size=m) < pi0
    null_scores = rng.normal(mu0, 1.0, size=m)
    supp_scores = rng.normal(mu1, 1.0, size=m)
    test = np.where(is_null, null_scores, supp_scores)
    labels = ~is_null
    return test, labels


def gen_independent(
    rng: np.random.Generator, n_cal: int, m: int, pi0: float, mu0: float, mu1: float, **_: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cal = rng.normal(mu0, 1.0, size=n_cal)
    test, labels = _draw_test(rng, m, pi0, mu0, mu1)
    return cal, test, labels


def gen_correlated(
    rng: np.random.Generator,
    n_cal: int,
    m: int,
    pi0: float,
    mu0: float,
    mu1: float,
    rho: float = 0.2,
    **_: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test scores share a latent confounder z to induce correlation rho.

    Calibration stays iid.  Within an answer, the m test scores are
        score_i = mean_i + sqrt(rho) * z + sqrt(1 - rho) * eps_i
    so Cov(score_i, score_j) / Var(score_i) = rho for any i != j.
    Marginally each test score is still N(mean_i, 1).  Under the unsupported
    null, the marginal matches the calibration distribution => p-values remain
    super-uniform, so PRDS holds and BH should still control FDR.
    """
    cal = rng.normal(mu0, 1.0, size=n_cal)
    is_null = rng.uniform(size=m) < pi0
    means = np.where(is_null, mu0, mu1)
    z = rng.normal(0.0, 1.0)
    eps = rng.normal(0.0, 1.0, size=m)
    test = means + np.sqrt(rho) * z + np.sqrt(max(0.0, 1.0 - rho)) * eps
    labels = ~is_null
    return cal, test, labels


def gen_avalanche(
    rng: np.random.Generator,
    n_cal: int,
    m: int,
    pi0: float,
    mu0: float,
    mu1: float,
    p_avalanche: float = 0.3,
    mu_avalanche: float = 1.5,
    corruption_fraction: float = 1.0,
    **_: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cascading entity error: with prob p_avalanche, an early-claim error
    contaminates a subset of downstream claims.  Specifically, with prob
    p_avalanche we mark a contiguous prefix of size ceil(corruption_fraction*m)
    as null AND draw their scores from a shifted distribution N(mu_avalanche, 1)
    (verifier fooled by surface similarity).  The shift breaks exchangeability
    so null p-values are NOT super-uniform => BH may exceed nominal alpha.
    The remaining claims are drawn from the standard mixture.
    """
    cal = rng.normal(mu0, 1.0, size=n_cal)
    if rng.uniform() < p_avalanche:
        k = max(1, int(np.ceil(corruption_fraction * m)))
        test = np.empty(m, dtype=float)
        labels = np.zeros(m, dtype=bool)
        test[:k] = rng.normal(mu_avalanche, 1.0, size=k)
        if k < m:
            tail_test, tail_labels = _draw_test(rng, m - k, pi0, mu0, mu1)
            test[k:] = tail_test
            labels[k:] = tail_labels
    else:
        test, labels = _draw_test(rng, m, pi0, mu0, mu1)
    return cal, test, labels


def run_one_trial(
    cal: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray,
    alphas: List[float],
    methods: List[str],
    lead_threshold: float,
) -> Dict[float, Dict[str, Tuple[int, int, int, int]]]:
    """Returns {alpha: {method: (V, R, TP, P)}} where
    V=false discoveries, R=accepted, TP=true positives among accepted, P=#supported.
    """
    p_values = conformal_p_values(test.tolist(), cal.tolist())
    out: Dict[float, Dict[str, Tuple[int, int, int, int]]] = {}
    for alpha in alphas:
        out[alpha] = {}
        for method in methods:
            if method == "adaptive":
                res = adaptive_fdr_select(
                    p_values,
                    alpha=alpha,
                    scores=test.tolist(),
                    lead_threshold=lead_threshold,
                    top2_gap=0.05,
                )
            else:
                res = fdr_select(p_values, alpha=alpha, method=method)
            accepted = np.asarray(res.accepted, dtype=bool)
            V = int(np.sum(accepted & ~labels))
            R = int(np.sum(accepted))
            TP = int(np.sum(accepted & labels))
            P = int(np.sum(labels))
            out[alpha][method] = (V, R, TP, P)
    return out


def run_scenario(
    name: str,
    generator: Callable,
    gen_kwargs: Dict[str, float],
    *,
    n_trials: int,
    n_cal: int,
    m_test: int,
    pi0: float,
    mu0: float,
    mu1: float,
    alphas: List[float],
    methods: List[str],
    lead_quantile: float,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)

    bookkeeping = {
        a: {
            mth: {"fdp_per_trial": [], "tpr_per_trial": [], "R_per_trial": [], "V_total": 0, "R_total": 0, "TP_total": 0, "P_total": 0}
            for mth in methods
        }
        for a in alphas
    }

    t0 = time.time()
    for _ in range(n_trials):
        cal, test, labels = generator(rng, n_cal, m_test, pi0, mu0, mu1, **gen_kwargs)
        lead_threshold = float(np.quantile(cal, lead_quantile))
        per_trial = run_one_trial(cal, test, labels, alphas, methods, lead_threshold)
        for alpha in alphas:
            for method in methods:
                V, R, TP, P = per_trial[alpha][method]
                bk = bookkeeping[alpha][method]
                bk["fdp_per_trial"].append(V / max(1, R))
                bk["tpr_per_trial"].append(TP / max(1, P))
                bk["R_per_trial"].append(R)
                bk["V_total"] += V
                bk["R_total"] += R
                bk["TP_total"] += TP
                bk["P_total"] += P

    elapsed = time.time() - t0

    summary = {"scenario": name, "kwargs": gen_kwargs, "elapsed_s": elapsed, "alphas": {}}
    for alpha in alphas:
        summary["alphas"][f"{alpha:.2f}"] = {}
        for method in methods:
            bk = bookkeeping[alpha][method]
            fdp = np.asarray(bk["fdp_per_trial"], dtype=float)
            tpr = np.asarray(bk["tpr_per_trial"], dtype=float)
            accepted = np.asarray(bk["R_per_trial"], dtype=float)
            summary["alphas"][f"{alpha:.2f}"][method] = {
                "fdr_per_answer": float(fdp.mean()),
                "fdr_per_answer_se": float(fdp.std(ddof=1) / np.sqrt(len(fdp))) if len(fdp) > 1 else 0.0,
                "fdr_pooled": (bk["V_total"] / bk["R_total"]) if bk["R_total"] > 0 else 0.0,
                "power": float(tpr.mean()),
                "power_se": float(tpr.std(ddof=1) / np.sqrt(len(tpr))) if len(tpr) > 1 else 0.0,
                "abstention": float(np.mean(1.0 - accepted / m_test)) if len(accepted) else 0.0,
                "n_trials": int(len(fdp)),
                "fdr_violation": bool(fdp.mean() > alpha + 1e-9),
            }
    return summary


def _ensure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_fdr_grid(all_results: Dict[str, Dict], alphas: List[float], methods: List[str], out_path: Path) -> None:
    plt = _ensure_matplotlib()
    scenarios = list(all_results.keys())
    n = len(scenarios)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), sharey=True)
    if n == 1:
        axes = [axes]
    colors = {"bh": "#1f77b4", "by": "#2ca02c", "adaptive": "#ff7f0e"}
    markers = {"bh": "o", "by": "D", "adaptive": "s"}

    for ax, scen in zip(axes, scenarios):
        data = all_results[scen]["alphas"]
        ax.plot(alphas, alphas, "k--", alpha=0.5, label="target", linewidth=1.2)
        for method in methods:
            fdrs = [data[f"{a:.2f}"][method]["fdr_per_answer"] for a in alphas]
            ses = [data[f"{a:.2f}"][method]["fdr_per_answer_se"] for a in alphas]
            ax.errorbar(
                alphas,
                fdrs,
                yerr=ses,
                marker=markers[method],
                color=colors[method],
                label=method.upper(),
                capsize=3,
                linewidth=1.6,
                markersize=6,
            )
        ax.set_title(scen, fontsize=10)
        ax.set_xlabel(r"target $\alpha$")
        ax.grid(alpha=0.3)
        max_fdr = max(0.25, max(data[f"{a:.2f}"][m]["fdr_per_answer"] for a in alphas for m in methods) + 0.05)
        ax.set_ylim(0, max_fdr)
    axes[0].set_ylabel("achieved per-answer FDR")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Conformal + BH/BY: synthetic FDR control", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_power_grid(all_results: Dict[str, Dict], alphas: List[float], methods: List[str], out_path: Path) -> None:
    plt = _ensure_matplotlib()
    scenarios = list(all_results.keys())
    n = len(scenarios)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), sharey=True)
    if n == 1:
        axes = [axes]
    colors = {"bh": "#1f77b4", "by": "#2ca02c", "adaptive": "#ff7f0e"}
    markers = {"bh": "o", "by": "D", "adaptive": "s"}
    for ax, scen in zip(axes, scenarios):
        data = all_results[scen]["alphas"]
        for method in methods:
            powers = [data[f"{a:.2f}"][method]["power"] for a in alphas]
            ax.plot(alphas, powers, marker=markers[method], color=colors[method], label=method.upper(), linewidth=1.6, markersize=6)
        ax.set_title(scen, fontsize=10)
        ax.set_xlabel(r"target $\alpha$")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("power (accepted supported / supported)")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Conformal + BH/BY: synthetic power", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_violation_summary(all_results: Dict[str, Dict], alphas: List[float], methods: List[str], out_path: Path) -> None:
    """Bar chart: per (scenario, method) how often achieved FDR > alpha."""
    plt = _ensure_matplotlib()
    scenarios = list(all_results.keys())
    width = 0.25
    x = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {"bh": "#1f77b4", "by": "#2ca02c", "adaptive": "#ff7f0e"}
    for i, method in enumerate(methods):
        violations = []
        for scen in scenarios:
            v = sum(1 for a in alphas if all_results[scen]["alphas"][f"{a:.2f}"][method]["fdr_violation"])
            violations.append(v)
        ax.bar(x + (i - 1) * width, violations, width, label=method.upper(), color=colors[method])
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_ylabel(f"# violations of FDR <= alpha (out of {len(alphas)} alphas)")
    ax.set_title("FDR-violation count per scenario")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic Monte Carlo validation for conformal + BH/BY.")
    parser.add_argument("--out-dir", default="results/synthetic")
    parser.add_argument("--n-trials", type=int, default=2000)
    parser.add_argument("--n-cal", type=int, default=2000)
    parser.add_argument("--m-test", type=int, default=20)
    parser.add_argument("--pi-0", type=float, default=0.30, help="Fraction of unsupported test claims")
    parser.add_argument("--mu-0", type=float, default=0.0)
    parser.add_argument("--mu-1", type=float, default=2.5)
    parser.add_argument("--p-avalanche", type=float, default=0.30)
    parser.add_argument("--mu-avalanche", type=float, default=1.5)
    parser.add_argument("--lead-quantile", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", nargs="+", default=None, help="Subset of scenario names to run.")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    alphas = [0.05, 0.10, 0.15, 0.20]
    methods = ["bh", "by", "adaptive"]

    all_scenarios = {
        "independent": (gen_independent, {}),
        "corr_rho_0.2": (gen_correlated, {"rho": 0.2}),
        "corr_rho_0.5": (gen_correlated, {"rho": 0.5}),
        "corr_rho_0.85": (gen_correlated, {"rho": 0.85}),
        "avalanche_mild": (
            gen_avalanche,
            {"p_avalanche": 0.15, "mu_avalanche": 0.5, "corruption_fraction": 0.5},
        ),
        "avalanche_moderate": (
            gen_avalanche,
            {"p_avalanche": 0.20, "mu_avalanche": 0.8, "corruption_fraction": 0.7},
        ),
        "avalanche_severe": (
            gen_avalanche,
            {"p_avalanche": args.p_avalanche, "mu_avalanche": args.mu_avalanche, "corruption_fraction": 1.0},
        ),
    }
    if args.scenarios:
        all_scenarios = {k: v for k, v in all_scenarios.items() if k in args.scenarios}

    print(
        "Config: n_trials={n_trials} n_cal={n_cal} m_test={m_test} pi_0={pi0} mu_0={mu0} mu_1={mu1}".format(
            n_trials=args.n_trials,
            n_cal=args.n_cal,
            m_test=args.m_test,
            pi0=args.pi_0,
            mu0=args.mu_0,
            mu1=args.mu_1,
        )
    )

    all_results: Dict[str, Dict] = {}
    for scen_name, (gen, kwargs) in all_scenarios.items():
        print(f"[scenario] {scen_name} kwargs={kwargs}")
        result = run_scenario(
            scen_name,
            gen,
            kwargs,
            n_trials=args.n_trials,
            n_cal=args.n_cal,
            m_test=args.m_test,
            pi0=args.pi_0,
            mu0=args.mu_0,
            mu1=args.mu_1,
            alphas=alphas,
            methods=methods,
            lead_quantile=args.lead_quantile,
            seed=args.seed,
        )
        all_results[scen_name] = result
        for a in alphas:
            row = result["alphas"][f"{a:.2f}"]
            print(
                "  alpha={:.2f}: BH FDR={:.3f} (pool {:.3f}) | BY FDR={:.3f} (pool {:.3f}) | Adapt FDR={:.3f} | BH/BY/Adapt power={:.2f}/{:.2f}/{:.2f}".format(
                    a,
                    row["bh"]["fdr_per_answer"],
                    row["bh"]["fdr_pooled"],
                    row["by"]["fdr_per_answer"],
                    row["by"]["fdr_pooled"],
                    row["adaptive"]["fdr_per_answer"],
                    row["bh"]["power"],
                    row["by"]["power"],
                    row["adaptive"]["power"],
                )
            )

    json_path = out / "synthetic_validation.json"
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(
            {
                "config": vars(args),
                "alphas": alphas,
                "methods": methods,
                "results": all_results,
            },
            fp,
            indent=2,
            sort_keys=True,
        )
    print(f"Wrote {json_path}")

    plot_fdr_grid(all_results, alphas, methods, out / "fig_synth_fdr.png")
    plot_power_grid(all_results, alphas, methods, out / "fig_synth_power.png")
    plot_violation_summary(all_results, alphas, methods, out / "fig_synth_violations.png")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
