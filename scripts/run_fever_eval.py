"""Multi-seed FEVER evaluation driver.

Reads a pre-scored JSONL, then for each random seed:
  - Samples 2000 unsupported calibration scores from train REFUTES.
  - Computes conformal p-values and runs BH and BY at alpha in {.05, .10, .15, .20}.
  - Also runs the iso-abstention baselines (vanilla / heuristic / selective /
    calibrated threshold / RCPS-like) on the same test set.

Outputs:
  metrics_per_seed.json    every (seed, method, alpha) row
  metrics_summary.json     mean +- std aggregated across seeds  for the paper's
                           main FEVER row at alpha = 0.10
  alpha_sweep.json         per-method achieved FDR vs. target alpha
  fever_main.csv           flat table for easy spreadsheet inspection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.baselines import run_all_baselines
from citeguard.conformal import calibration_null_scores, conformal_p_values
from citeguard.fdr import adaptive_fdr_select, fdr_select
from citeguard.io import read_jsonl, write_jsonl
from citeguard.metrics import compute_metrics
from citeguard.pipeline import split_calibration_test
from citeguard.schema import ClaimRecord


def fast_pooled_fdr_ci(records: List[ClaimRecord], samples: int, seed: int, level: float = 0.95) -> List[float]:
    """Vectorized claim-level bootstrap CI for the pooled FDR.

    100x faster than `bootstrap_ci` because it avoids the per-sample
    `compute_metrics` call (which rebuilds answer-level groupings).
    """
    if samples <= 0 or not records:
        return [0.0, 0.0]
    accepted = np.asarray([bool(r.accepted) for r in records])
    supported = np.asarray([r.supported is True for r in records])
    n = len(records)
    rng = np.random.default_rng(seed)
    fdrs = np.empty(samples)
    for i in range(samples):
        idx = rng.integers(0, n, size=n)
        a = accepted[idx]
        s = supported[idx]
        R = int(a.sum())
        V = int(np.logical_and(a, ~s).sum())
        fdrs[i] = V / max(1, R)
    lo = (1 - level) / 2
    hi = 1 - lo
    return [float(np.quantile(fdrs, lo)), float(np.quantile(fdrs, hi))]


def to_records(rows: List[dict]) -> List[ClaimRecord]:
    return [ClaimRecord.from_dict(r) for r in rows]


def regroup_into_pseudo_answers(records: List[ClaimRecord], group_size: int, seed: int) -> List[ClaimRecord]:
    """Each FEVER row is a single (claim, evidence) pair, but the paper applies
    BH/BY *within an answer* (m = claims per answer, ~5-10).  To mimic the
    paper's effective m, we randomly bucket test rows into pseudo-answers of
    size `group_size`, deterministic per seed.

    The bucketing only changes `answer_id` and `claim_index`; scores and labels
    are preserved.
    """
    if group_size <= 1:
        return records
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(records))
    out: List[ClaimRecord] = []
    for new_idx, orig_idx in enumerate(order):
        rec = ClaimRecord.from_dict(records[int(orig_idx)].to_dict())
        bucket = new_idx // group_size
        rec.answer_id = f"pseudo-ans-{bucket:05d}-seed{seed}"
        rec.query_id = rec.answer_id
        rec.claim_index = new_idx % group_size
        out.append(rec)
    return out


def select_per_answer(test: List[ClaimRecord], cal_scores: List[float], alpha: float, method: str) -> List[ClaimRecord]:
    """Run FDR selection within each pseudo-answer separately, then concatenate.

    P-values are still computed globally against the shared calibration pool
    (paper formula); only the BH/BY rank-thresholding is restricted to the
    answer's m claims.
    """
    by_answer: Dict[str, List[int]] = {}
    for i, r in enumerate(test):
        by_answer.setdefault(r.answer_id, []).append(i)
    scores = [float(r.score) for r in test]
    p_global = conformal_p_values(scores, cal_scores)
    out_records = [ClaimRecord.from_dict(r.to_dict()) for r in test]
    for r, p in zip(out_records, p_global):
        r.p_value = float(p)
    for aid, indices in by_answer.items():
        sub_scores = [scores[i] for i in indices]
        sub_p = [p_global[i] for i in indices]
        if method == "adaptive":
            lead = float(np.quantile(cal_scores, 0.20))
            res = adaptive_fdr_select(sub_p, alpha=alpha, scores=sub_scores, lead_threshold=lead, top2_gap=0.05)
        else:
            res = fdr_select(sub_p, alpha=alpha, method=method)
        for j, accepted in zip(indices, res.accepted):
            out_records[j].accepted = bool(accepted)
            out_records[j].method = res.method_used
    return out_records


def select_pooled(test: List[ClaimRecord], cal_scores: List[float], alpha: float, method: str) -> List[ClaimRecord]:
    """Apply BH/BY to the full m=|test| pool (single-group mode)."""
    scores = [float(r.score) for r in test]
    p_values = conformal_p_values(scores, cal_scores)
    if method == "adaptive":
        lead = float(np.quantile(cal_scores, 0.20))
        result = adaptive_fdr_select(p_values, alpha=alpha, scores=scores, lead_threshold=lead, top2_gap=0.05)
    else:
        result = fdr_select(p_values, alpha=alpha, method=method)
    out = []
    for r, p, accepted in zip(test, p_values, result.accepted):
        rr = ClaimRecord.from_dict(r.to_dict())
        rr.p_value = float(p)
        rr.accepted = bool(accepted)
        rr.method = result.method_used
        out.append(rr)
    return out


def metrics_with_meta(records: List[ClaimRecord], *, method: str, alpha: float, seed: int, ci_samples: int = 200) -> Dict:
    m = compute_metrics(records)
    if ci_samples > 0:
        m["fdr_ci"] = fast_pooled_fdr_ci(records, samples=ci_samples, seed=seed)
    m["method"] = method
    m["alpha"] = alpha
    m["seed"] = seed
    return m


def aggregate(rows: List[Dict], keys=("method", "alpha")) -> List[Dict]:
    """Return mean +- std for the listed numeric metrics across seeds."""
    numeric_fields = [
        "fdr",
        "citation_precision",
        "abstention_rate",
        "coverage",
        "per_answer_fdr",
        "answer_level_coverage",
        "accepted",
        "false_discoveries",
        "supported_accepted",
    ]
    grouped: Dict[tuple, List[Dict]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in keys)
        grouped.setdefault(key, []).append(row)
    out = []
    for key, group in grouped.items():
        agg = {k: v for k, v in zip(keys, key)}
        agg["n_seeds"] = len(group)
        for f in numeric_fields:
            vals = [g[f] for g in group if g.get(f) is not None]
            if not vals:
                continue
            agg[f"{f}_mean"] = float(np.mean(vals))
            agg[f"{f}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if "alpha" in agg:
            agg["fdr_violation_rate"] = float(np.mean([g["fdr"] > agg["alpha"] for g in group]))
        out.append(agg)
    return out


def write_main_csv(rows: List[Dict], path: Path) -> None:
    import csv

    fieldnames = sorted({k for row in rows for k in row.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", required=True, help="JSONL with pre-computed `score` field.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    parser.add_argument("--methods", nargs="+", default=["bh", "by", "adaptive"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--n-cal", type=int, default=2000)
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    parser.add_argument("--save-selected", action="store_true", help="Also dump per-seed selected JSONL (large).")
    parser.add_argument(
        "--group-size",
        type=int,
        default=10,
        help="Bucket size for pseudo-answers; the paper applies BH/BY within each answer (m=claims per answer). Set to 1 for pooled FDR.",
    )
    parser.add_argument(
        "--support-fraction",
        type=float,
        default=None,
        help=(
            "If set, resample the test set to have this fraction of SUPPORTS "
            "(rest REFUTES).  Use 0.716 to mimic the paper's RAG-generated "
            "distribution; FEVER raw is 0.50."
        ),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(args.scored)
    records = to_records(rows)
    cal_pool, test = split_calibration_test(records)
    print(f"calibration pool size = {len(cal_pool)}; test size = {len(test)}", flush=True)
    n_supported_test = sum(1 for r in test if r.supported)
    print(f"  test  supports={n_supported_test}  refutes={len(test) - n_supported_test}", flush=True)

    if args.support_fraction is not None:
        rng_resample = np.random.default_rng(0)
        sup = [r for r in test if r.supported is True]
        ref = [r for r in test if r.supported is False]
        target_frac = float(args.support_fraction)
        n_sup_keep = min(len(sup), int(round(target_frac * (len(sup) + len(ref)))))
        n_ref_keep = min(len(ref), int(round((1 - target_frac) * (n_sup_keep / target_frac))))
        sup_idx = rng_resample.choice(len(sup), size=n_sup_keep, replace=False)
        ref_idx = rng_resample.choice(len(ref), size=n_ref_keep, replace=False)
        test = [sup[i] for i in sup_idx] + [ref[i] for i in ref_idx]
        rng_resample.shuffle(test)
        n_supported_test = sum(1 for r in test if r.supported)
        print(
            f"  resampled test -> {len(test)} rows (target support_fraction={target_frac:.3f}; achieved={n_supported_test/len(test):.3f})",
            flush=True,
        )

    cal_scores_pool = [float(r.score) for r in cal_pool]
    cal_labels_pool = [bool(r.supported) if r.supported is not None else False for r in cal_pool]

    main_alpha = 0.10
    citeguard_per_seed: List[Dict] = []
    baseline_per_seed: List[Dict] = []
    alpha_sweep_per_seed: List[Dict] = []

    for seed in args.seeds:
        cal_sample = calibration_null_scores(cal_scores_pool, cal_labels_pool, size=args.n_cal, seed=seed)
        test_grouped = regroup_into_pseudo_answers(test, group_size=args.group_size, seed=seed)

        for alpha in args.alphas:
            for method in args.methods:
                if args.group_size and args.group_size > 1:
                    selected = select_per_answer(test_grouped, cal_sample, alpha=alpha, method=method)
                else:
                    selected = select_pooled(test, cal_sample, alpha=alpha, method=method)
                m = metrics_with_meta(selected, method=method, alpha=alpha, seed=seed, ci_samples=args.bootstrap_samples)
                alpha_sweep_per_seed.append(m)
                if abs(alpha - main_alpha) < 1e-9:
                    citeguard_per_seed.append(m)
                if args.save_selected and abs(alpha - main_alpha) < 1e-9:
                    write_jsonl(out_dir / f"selected_{method}_alpha{alpha:.2f}_seed{seed}.jsonl", [r.to_dict() for r in selected])

        baseline_input = test_grouped if args.group_size > 1 else test
        for name, selected in run_all_baselines(baseline_input, alpha=main_alpha).items():
            m = metrics_with_meta(selected, method=name, alpha=main_alpha, seed=seed, ci_samples=args.bootstrap_samples)
            baseline_per_seed.append(m)

        def _find(rows, name):
            for r in rows[::-1]:
                if r.get("method") == name and abs(r.get("alpha", -1) - main_alpha) < 1e-9:
                    return r
            return None

        bh_row = _find(citeguard_per_seed, "bh")
        by_row = _find(citeguard_per_seed, "by")
        van_row = _find(baseline_per_seed, "vanilla_rag")
        print(
            "  seed {s}: BH FDR={b:.3f}  BY FDR={y:.3f}  vanilla FDR={v:.3f}".format(
                s=seed,
                b=(bh_row or {}).get("fdr", float("nan")),
                y=(by_row or {}).get("fdr", float("nan")),
                v=(van_row or {}).get("fdr", float("nan")),
            ),
            flush=True,
        )

    main_per_seed = citeguard_per_seed + baseline_per_seed
    summary_main = aggregate(main_per_seed, keys=("method",))
    summary_alpha = aggregate(alpha_sweep_per_seed, keys=("method", "alpha"))

    with (out_dir / "metrics_per_seed.json").open("w", encoding="utf-8") as fp:
        json.dump({"main": main_per_seed, "alpha_sweep": alpha_sweep_per_seed}, fp, indent=2, sort_keys=True)
    with (out_dir / "metrics_summary.json").open("w", encoding="utf-8") as fp:
        json.dump({"main_alpha=0.10": summary_main, "alpha_sweep": summary_alpha}, fp, indent=2, sort_keys=True)
    write_main_csv(summary_main, out_dir / "fever_main.csv")
    write_main_csv(summary_alpha, out_dir / "fever_alpha_sweep.csv")

    print("\n=== FEVER summary at alpha=0.10, mean +/- std over seeds ===")
    fmt = "{name:>22s}  Cit.P={cp:.3f}+/-{cps:.3f}  FDR={fdr:.3f}+/-{fdrs:.3f}  Abst={abs:.3f}+/-{abss:.3f}  Cov={cv:.3f}+/-{cvs:.3f}"
    for row in sorted(summary_main, key=lambda r: r["fdr_mean"]):
        print(
            fmt.format(
                name=row["method"],
                cp=row["citation_precision_mean"],
                cps=row.get("citation_precision_std", 0.0),
                fdr=row["fdr_mean"],
                fdrs=row.get("fdr_std", 0.0),
                abs=row["abstention_rate_mean"],
                abss=row.get("abstention_rate_std", 0.0),
                cv=row["coverage_mean"],
                cvs=row.get("coverage_std", 0.0),
            )
        )

    print("\n=== Alpha sweep (BH and BY only) ===")
    for row in sorted(summary_alpha, key=lambda r: (r["method"], r["alpha"])):
        if row["method"] not in {"bh", "by", "adaptive"}:
            continue
        print(
            "  method={m:>10s}  alpha={a:.2f}  achieved FDR={f:.3f}+/-{fs:.3f}  Abst={ab:.3f}  Cov={cv:.3f}".format(
                m=row["method"],
                a=row["alpha"],
                f=row["fdr_mean"],
                fs=row.get("fdr_std", 0.0),
                ab=row["abstention_rate_mean"],
                cv=row["coverage_mean"],
            )
        )


if __name__ == "__main__":
    main()
