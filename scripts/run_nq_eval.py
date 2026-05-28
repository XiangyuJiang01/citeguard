"""Multi-seed NQ evaluation driver.

Input: nq_pipeline.jsonl   (one JSON object per question, with `claims[].score`
                            and `claims[].supported` produced by an external
                            LLM-based judge of your choice.)

For each random seed we
  1. shuffle the *questions* and put 50 % into a calibration pool (we only keep
     the Y=0 claims as the conformal null distribution) and 50 % into the test
     pool (used for FDR evaluation).
  2. compute conformal p-values per claim (against the calibration null pool).
  3. run BH / BY / Adaptive FDR selection **within each question** (the natural
     answer-level grouping in NQ) at alpha in {.05, .10, .15, .20}.
  4. evaluate the same test pool with the standard baselines (vanilla, top-K,
     calibrated threshold, selective prediction, RCPS-like).

Outputs (mirrors run_fever_eval.py):
  metrics_per_seed.json    every (seed, method, alpha) row
  metrics_summary.json     mean +- std aggregated over seeds at alpha=0.10
  alpha_sweep.json         per-method achieved FDR vs. target alpha
  nq_main.csv / nq_alpha_sweep.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.baselines import run_all_baselines
from citeguard.conformal import calibration_null_scores, conformal_p_values
from citeguard.fdr import adaptive_fdr_select, fdr_select
from citeguard.metrics import compute_metrics
from citeguard.schema import ClaimRecord


def load_pipeline(path: str) -> List[ClaimRecord]:
    """Flatten nq_pipeline.jsonl into one ClaimRecord per claim."""
    out: List[ClaimRecord] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["id"]
        for c in row.get("claims", []):
            if c.get("score") is None:
                continue
            rec = ClaimRecord(
                id=f"{qid}-{c['claim_index']}",
                query_id=qid,
                answer_id=qid,
                claim_index=int(c["claim_index"]),
                query=row.get("question", ""),
                claim=c["claim"],
                evidence=[row.get("gold_passage", "")],
                supported=bool(c["supported"]),
                score=float(c["score"]),
                gold_answer="; ".join(row.get("gold_answers", []) or []),
                split="test",
                metadata={
                    "gold_answers": row.get("gold_answers", []) or [],
                    "evidence_used": row.get("evidence_used"),
                    "retrieval_source": row.get("retrieval_source"),
                },
            )
            out.append(rec)
    return out


def split_questions(records: List[ClaimRecord], cal_frac: float, seed: int) -> tuple[List[ClaimRecord], List[ClaimRecord]]:
    """Random per-question split: cal_frac of questions go to calibration."""
    qids = sorted({r.query_id for r in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    n_cal = int(round(cal_frac * len(qids)))
    cal_qids = set(qids[:n_cal])
    cal = [r for r in records if r.query_id in cal_qids]
    test = [r for r in records if r.query_id not in cal_qids]
    return cal, test


def fast_pooled_fdr_ci(records: List[ClaimRecord], samples: int, seed: int, level: float = 0.95) -> List[float]:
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


def select_per_answer(test: List[ClaimRecord], cal_scores: List[float], alpha: float, method: str) -> List[ClaimRecord]:
    """Run BH/BY/Adaptive within each NQ question (= answer)."""
    by_answer: Dict[str, List[int]] = {}
    for i, r in enumerate(test):
        by_answer.setdefault(r.answer_id, []).append(i)
    scores = [float(r.score) for r in test]
    p_global = conformal_p_values(scores, cal_scores)
    out_records = [ClaimRecord.from_dict(r.to_dict()) for r in test]
    for r, p in zip(out_records, p_global):
        r.p_value = float(p)
    for indices in by_answer.values():
        sub_p = [p_global[i] for i in indices]
        sub_scores = [scores[i] for i in indices]
        if method == "adaptive":
            lead = float(np.quantile(cal_scores, 0.20)) if cal_scores else 0.0
            res = adaptive_fdr_select(sub_p, alpha=alpha, scores=sub_scores, lead_threshold=lead, top2_gap=0.05)
        else:
            res = fdr_select(sub_p, alpha=alpha, method=method)
        for j, accepted in zip(indices, res.accepted):
            out_records[j].accepted = bool(accepted)
            out_records[j].method = res.method_used
    return out_records


def metrics_with_meta(records: List[ClaimRecord], *, method: str, alpha: float, seed: int, ci_samples: int = 200) -> Dict:
    m = compute_metrics(records)
    if ci_samples > 0:
        m["fdr_ci"] = fast_pooled_fdr_ci(records, samples=ci_samples, seed=seed)
    m["method"] = method
    m["alpha"] = alpha
    m["seed"] = seed
    return m


def aggregate(rows: List[Dict], keys=("method", "alpha")) -> List[Dict]:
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
        "em_at_acc",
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


def write_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", required=True, help="JSONL produced by your NQ generation pipeline (one JSON per question with claims[].score and claims[].supported)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    parser.add_argument("--methods", nargs="+", default=["bh", "by", "adaptive"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--cal-frac", type=float, default=0.5, help="Fraction of questions held out for calibration")
    parser.add_argument(
        "--n-cal",
        type=int,
        default=2000,
        help="Maximum number of null calibration scores to sample without replacement; uses all available null scores if fewer.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_pipeline(args.pipeline)
    n_questions = len({r.query_id for r in records})
    n_supported = sum(1 for r in records if r.supported)
    print(
        f"loaded {n_questions} questions / {len(records)} claims "
        f"(supported={n_supported}, unsupported={len(records) - n_supported})",
        flush=True,
    )

    main_alpha = 0.10
    citeguard_per_seed: List[Dict] = []
    baseline_per_seed: List[Dict] = []
    alpha_sweep_per_seed: List[Dict] = []

    for seed in args.seeds:
        cal, test = split_questions(records, cal_frac=args.cal_frac, seed=seed)
        cal_neg = [r for r in cal if r.supported is False]
        cal_scores = [float(r.score) for r in cal_neg]
        cal_labels = [False] * len(cal_neg)
        if not cal_scores:
            print(f"  seed {seed}: no Y=0 calibration claims -- skipping", flush=True)
            continue
        cal_sample = calibration_null_scores(cal_scores, cal_labels, size=args.n_cal, seed=seed)

        for alpha in args.alphas:
            for method in args.methods:
                selected = select_per_answer(test, cal_sample, alpha=alpha, method=method)
                m = metrics_with_meta(selected, method=method, alpha=alpha, seed=seed, ci_samples=args.bootstrap_samples)
                alpha_sweep_per_seed.append(m)
                if abs(alpha - main_alpha) < 1e-9:
                    citeguard_per_seed.append(m)

        for name, selected in run_all_baselines(test, alpha=main_alpha).items():
            m = metrics_with_meta(selected, method=name, alpha=main_alpha, seed=seed, ci_samples=args.bootstrap_samples)
            baseline_per_seed.append(m)

        bh = next((r for r in citeguard_per_seed[::-1] if r["method"] == "bh" and r["seed"] == seed), {})
        by = next((r for r in citeguard_per_seed[::-1] if r["method"] == "by" and r["seed"] == seed), {})
        van = next((r for r in baseline_per_seed[::-1] if r["method"] == "vanilla_rag" and r["seed"] == seed), {})
        print(
            f"  seed {seed}: |cal_neg|={len(cal_neg)}  |test|={len(test)}  "
            f"BH FDR={bh.get('fdr', float('nan')):.3f}  BY FDR={by.get('fdr', float('nan')):.3f}  "
            f"vanilla FDR={van.get('fdr', float('nan')):.3f}",
            flush=True,
        )

    main_per_seed = citeguard_per_seed + baseline_per_seed
    summary_main = aggregate(main_per_seed, keys=("method",))
    summary_alpha = aggregate(alpha_sweep_per_seed, keys=("method", "alpha"))

    with (out_dir / "metrics_per_seed.json").open("w", encoding="utf-8") as fp:
        json.dump({"main": main_per_seed, "alpha_sweep": alpha_sweep_per_seed}, fp, indent=2, sort_keys=True)
    with (out_dir / "metrics_summary.json").open("w", encoding="utf-8") as fp:
        json.dump({"main_alpha=0.10": summary_main, "alpha_sweep": summary_alpha}, fp, indent=2, sort_keys=True)
    write_csv(summary_main, out_dir / "nq_main.csv")
    write_csv(summary_alpha, out_dir / "nq_alpha_sweep.csv")

    print("\n=== NQ summary at alpha=0.10, mean +/- std over seeds ===")
    fmt = "{name:>22s}  Cit.P={cp:.3f}+/-{cps:.3f}  FDR={fdr:.3f}+/-{fdrs:.3f}  Abst={abs:.3f}+/-{abss:.3f}  Cov={cv:.3f}+/-{cvs:.3f}  AnsCov={ac:.3f}  EM@Acc={em:.3f}"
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
                ac=row.get("answer_level_coverage_mean", 0.0),
                em=row.get("em_at_acc_mean", 0.0),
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
