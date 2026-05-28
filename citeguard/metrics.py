"""Metrics used by the CiteGuard experiments."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from citeguard.schema import ClaimRecord


def pooled_counts(records: Sequence[ClaimRecord]) -> Dict[str, int]:
    accepted = [r for r in records if r.accepted]
    false = [r for r in accepted if r.supported is False]
    supported = [r for r in records if r.supported is True]
    true_supported_accepted = [r for r in accepted if r.supported is True]
    return {
        "total_claims": len(records),
        "accepted": len(accepted),
        "false_discoveries": len(false),
        "supported": len(supported),
        "supported_accepted": len(true_supported_accepted),
    }


def compute_metrics(records: Sequence[ClaimRecord]) -> Dict[str, Any]:
    counts = pooled_counts(records)
    total = max(1, counts["total_claims"])
    accepted = max(1, counts["accepted"])
    supported = max(1, counts["supported"])
    fdr = counts["false_discoveries"] / accepted
    metrics: Dict[str, Any] = {
        **counts,
        "fdr": fdr,
        "citation_precision": 1.0 - fdr,
        "abstention_rate": 1.0 - counts["accepted"] / total,
        "coverage": counts["supported_accepted"] / supported,
        "per_answer_fdr": per_answer_fdr(records),
        "answer_level_coverage": answer_level_coverage(records),
    }
    em = em_at_accepted(records)
    if em is not None:
        metrics["em_at_acc"] = em
    return metrics


def per_answer_fdr(records: Sequence[ClaimRecord]) -> float:
    by_answer = group_by_answer(records)
    if not by_answer:
        return 0.0
    fdps = []
    for answer_records in by_answer.values():
        counts = pooled_counts(answer_records)
        fdps.append(counts["false_discoveries"] / max(1, counts["accepted"]))
    return float(np.mean(fdps))


def answer_level_coverage(records: Sequence[ClaimRecord]) -> float:
    by_answer = group_by_answer(records)
    if not by_answer:
        return 0.0
    answered = sum(any(r.accepted for r in answer_records) for answer_records in by_answer.values())
    return answered / len(by_answer)


def em_at_accepted(records: Sequence[ClaimRecord]) -> float | None:
    by_answer = group_by_answer(records)
    scored = []
    for answer_records in by_answer.values():
        gold = next((r.gold_answer for r in answer_records if r.gold_answer), None)
        accepted_claims = [r.claim for r in sorted(answer_records, key=lambda r: r.claim_index) if r.accepted]
        if not gold or not accepted_claims:
            continue
        accepted_text = " ".join(accepted_claims).lower()
        scored.append(str(gold).lower() in accepted_text)
    if not scored:
        return None
    return float(np.mean(scored))


def group_by_answer(records: Iterable[ClaimRecord]) -> Dict[str, List[ClaimRecord]]:
    grouped: Dict[str, List[ClaimRecord]] = defaultdict(list)
    for record in records:
        grouped[record.answer_id].append(record)
    return dict(grouped)


def bootstrap_ci(
    records: Sequence[ClaimRecord],
    metric: str = "fdr",
    samples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> List[float]:
    """Claim-level bootstrap confidence interval."""

    if not records:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    values = []
    n = len(records)
    for _ in range(samples):
        idx = rng.integers(0, n, size=n)
        sample = [records[int(i)] for i in idx]
        values.append(float(compute_metrics(sample).get(metric, 0.0)))
    lo = (1 - level) / 2
    hi = 1 - lo
    return [float(np.quantile(values, lo)), float(np.quantile(values, hi))]
