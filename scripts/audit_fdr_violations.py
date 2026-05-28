"""Audit achieved FDR against target alpha for released result JSON files.

Supports both:
  * alpha_sweep.json from run_alpha_sweep.py / run_*_eval.py
  * synthetic_validation.json from run_synthetic_validation.py
"""

import json
import sys


def main(path):
    data = json.load(open(path, encoding="utf-8"))
    if "alpha_sweep" in data:
        audit_alpha_sweep(data["alpha_sweep"])
        return
    if "results" in data:
        audit_synthetic(data["results"])
        return
    raise KeyError("Expected either `alpha_sweep` or `results` in the JSON file")


def audit_alpha_sweep(sweep):
    print("Per-seed FDR for BH/BY/Adaptive at every alpha:")
    header = f"{'method':>10s} {'alpha':>5s}  {'per-seed FDRs':<40s}  max     violation"
    print(header)
    print("-" * len(header))
    total_viol = 0
    total_runs = 0
    for method in ["bh", "by", "adaptive"]:
        for alpha in [0.05, 0.10, 0.15, 0.20]:
            rows = [
                r for r in sweep
                if r["method"] == method and abs(r["alpha"] - alpha) < 1e-9
            ]
            rows.sort(key=lambda r: r["seed"])
            fdrs = [r["fdr"] for r in rows]
            if not fdrs:
                continue
            n_violate = sum(1 for f in fdrs if f > alpha + 1e-9)
            total_viol += n_violate
            total_runs += len(rows)
            flag = "!! VIOLATION" if n_violate else "OK"
            disp = [round(f, 3) for f in fdrs]
            print(
                f"{method:>10s} {alpha:>5.2f}  {str(disp):<40s}  {max(fdrs):.3f}   {n_violate}/{len(rows)}  {flag}"
            )
    print("-" * len(header))
    print(
        f"Total: {total_viol}/{total_runs} seed-level violations "
        f"({100*total_viol/max(1,total_runs):.1f}%)"
    )


def audit_synthetic(results):
    print("Synthetic FDR audit:")
    header = f"{'scenario':>18s} {'method':>10s} {'alpha':>5s}  per-answer  pooled  violation"
    print(header)
    print("-" * len(header))
    total_viol = 0
    total_runs = 0
    for scenario, result in results.items():
        for alpha_str, by_method in result.get("alphas", {}).items():
            alpha = float(alpha_str)
            for method in ["bh", "by", "adaptive"]:
                row = by_method.get(method)
                if not row:
                    continue
                fdr = float(row["fdr_per_answer"])
                pooled = float(row["fdr_pooled"])
                violates = fdr > alpha + 1e-9
                total_viol += int(violates)
                total_runs += 1
                flag = "!! VIOLATION" if violates else "OK"
                print(f"{scenario:>18s} {method:>10s} {alpha:>5.2f}  {fdr:>10.3f}  {pooled:>6.3f}  {flag}")
    print("-" * len(header))
    print(f"Total: {total_viol}/{total_runs} scenario-method-alpha violations")


if __name__ == "__main__":
    main(sys.argv[1])
