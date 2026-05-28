"""Per-seed honest audit: print every (method, alpha) and flag any seed whose
achieved FDR violates the target.  Use this to verify the 'FDR <= alpha at
every seed' claim is not an exaggeration.
"""

import json
import sys


def main(path):
    data = json.load(open(path, encoding="utf-8"))
    sweep = data["alpha_sweep"]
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


if __name__ == "__main__":
    main(sys.argv[1])
