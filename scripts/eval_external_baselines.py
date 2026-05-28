"""Evaluate external baseline JSONL outputs on the NQ-500 protocol.

Unlike run_nq_eval.py, this script does not apply CiteGuard.  It assumes each
claim already contains the baseline's binary decision in `claims[].accepted`
and the evaluation label in `claims[].supported`, then reports FDR/coverage
over the same question-level splits used by the NQ reproduction.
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

from citeguard.metrics import compute_metrics
from citeguard.schema import ClaimRecord


def load_records(path: str, method: str) -> List[ClaimRecord]:
    records: List[ClaimRecord] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = str(row["id"])
        for c in row.get("claims", []):
            if c.get("supported") is None:
                continue
            rec = ClaimRecord(
                id=f"{qid}-{c.get('claim_index', len(records))}",
                query_id=qid,
                answer_id=qid,
                claim_index=int(c.get("claim_index", 0)),
                query=row.get("question", ""),
                claim=c.get("claim", ""),
                evidence=[row.get("gold_passage", "")],
                supported=bool(c["supported"]),
                score=float(c.get("score", 1.0 if c.get("accepted") else 0.0)),
                gold_answer="; ".join(row.get("gold_answers", []) or []),
                accepted=bool(c.get("accepted", False)),
                method=method,
                metadata={
                    "baseline_reason": c.get("baseline_reason") or c.get("cove_reason") or c.get("selfrag_support"),
                    "judge_reason": c.get("judge_reason"),
                },
            )
            records.append(rec)
    return records


def split_questions(records: List[ClaimRecord], cal_frac: float, seed: int) -> tuple[List[ClaimRecord], List[ClaimRecord]]:
    qids = sorted({r.query_id for r in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    n_cal = int(round(cal_frac * len(qids)))
    cal_qids = set(qids[:n_cal])
    cal = [r for r in records if r.query_id in cal_qids]
    test = [r for r in records if r.query_id not in cal_qids]
    return cal, test


def aggregate(rows: List[Dict]) -> Dict:
    numeric = [
        "fdr",
        "citation_precision",
        "abstention_rate",
        "coverage",
        "per_answer_fdr",
        "answer_level_coverage",
        "accepted",
        "false_discoveries",
        "supported_accepted",
        "total_claims",
    ]
    out: Dict = {"n_seeds": len(rows)}
    for k in numeric:
        vals = [float(r[k]) for r in rows if k in r]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def write_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", required=True, help="External baseline JSONL")
    parser.add_argument("--method", required=True, help="Method label to report")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    parser.add_argument("--cal-frac", type=float, default=0.5, help="Only used to match NQ test folds")
    args = parser.parse_args()

    records = load_records(args.pipeline, method=args.method)
    qids = sorted({r.query_id for r in records})
    supported = sum(1 for r in records if r.supported is True)
    print(
        f"loaded {len(qids)} questions / {len(records)} claims "
        f"(supported={supported}, unsupported={len(records) - supported})",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed: List[Dict] = []
    for seed in args.seeds:
        _, test = split_questions(records, cal_frac=args.cal_frac, seed=seed)
        m = compute_metrics(test)
        m.update({"method": args.method, "seed": seed})
        per_seed.append(m)
        print(
            f"  seed {seed}: |test|={len(test)} FDR={m['fdr']:.3f} "
            f"Abst={m['abstention_rate']:.3f} Cov={m['coverage']:.3f} "
            f"AnsCov={m['answer_level_coverage']:.3f}",
            flush=True,
        )

    full = compute_metrics(records)
    full.update({"method": args.method, "seed": "full"})
    summary = aggregate(per_seed)
    summary.update({"method": args.method})

    with (out_dir / "metrics_per_seed.json").open("w", encoding="utf-8") as fh:
        json.dump({"per_seed": per_seed, "full": full}, fh, indent=2, sort_keys=True)
    with (out_dir / "metrics_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    write_csv(per_seed + [full], out_dir / "metrics.csv")

    print("\n=== Summary over NQ test folds ===")
    print(
        "{m:>18s}  Cit.P={cp:.3f}+/-{cps:.3f}  FDR={f:.3f}+/-{fs:.3f}  "
        "Abst={ab:.3f}+/-{abs:.3f}  Cov={cv:.3f}+/-{cvs:.3f}  AnsCov={ac:.3f}".format(
            m=args.method,
            cp=summary["citation_precision_mean"],
            cps=summary.get("citation_precision_std", 0.0),
            f=summary["fdr_mean"],
            fs=summary.get("fdr_std", 0.0),
            ab=summary["abstention_rate_mean"],
            abs=summary.get("abstention_rate_std", 0.0),
            cv=summary["coverage_mean"],
            cvs=summary.get("coverage_std", 0.0),
            ac=summary["answer_level_coverage_mean"],
        )
    )
    print(
        "full-dataset: FDR={:.3f} Abst={:.3f} Cov={:.3f} AnsCov={:.3f}".format(
            full["fdr"], full["abstention_rate"], full["coverage"], full["answer_level_coverage"]
        )
    )


if __name__ == "__main__":
    main()
