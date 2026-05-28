"""End-to-end CiteGuard selection pipeline."""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, Iterable, List, Sequence

import numpy as np

from citeguard.conformal import calibration_null_scores, conformal_p_values
from citeguard.fdr import adaptive_fdr_select, fdr_select
from citeguard.metrics import bootstrap_ci, compute_metrics, group_by_answer
from citeguard.schema import ClaimRecord


def split_calibration_test(records: Sequence[ClaimRecord]) -> tuple[List[ClaimRecord], List[ClaimRecord]]:
    cal = [r for r in records if r.split == "calibration"]
    test = [r for r in records if r.split != "calibration"]
    if not cal:
        cal = [r for r in records if r.supported is False]
    if not test:
        test = [r for r in records if r.split != "calibration"]
    return cal, test


def compute_null_scores(calibration_records: Sequence[ClaimRecord], size: int | None = None, seed: int = 0) -> List[float]:
    scores = [_require_score(r) for r in calibration_records]
    labels = [_require_label(r) for r in calibration_records]
    return calibration_null_scores(scores, labels, size=size, seed=seed)


def run_citeguard_records(
    records: Sequence[ClaimRecord],
    alpha: float,
    method: str,
    calibration_size: int | None = None,
    calibration_seed: int = 0,
    adaptive_config: Dict | None = None,
) -> List[ClaimRecord]:
    """Run conformal p-values and FDR selection per answer."""

    cal, test = split_calibration_test(records)
    null_scores = compute_null_scores(cal, size=calibration_size, seed=calibration_seed)
    selected = [ClaimRecord.from_dict(r.to_dict()) for r in test]

    for answer_id, answer_records in group_by_answer(selected).items():
        answer_records = sorted(answer_records, key=lambda r: r.claim_index)
        scores = [_require_score(r) for r in answer_records]
        p_values = conformal_p_values(scores, null_scores)
        if method.lower() == "adaptive":
            lead_threshold = None
            if adaptive_config and "lead_score_quantile" in adaptive_config:
                lead_threshold = float(np.quantile(null_scores, float(adaptive_config["lead_score_quantile"])))
            result = adaptive_fdr_select(
                p_values,
                alpha=alpha,
                scores=scores,
                lead_threshold=lead_threshold,
                top2_gap=float((adaptive_config or {}).get("top2_gap", 0.05)),
            )
        else:
            result = fdr_select(p_values, alpha=alpha, method=method)
        for record, p_value, accepted in zip(answer_records, p_values, result.accepted):
            record.p_value = float(p_value)
            record.accepted = bool(accepted)
            record.method = result.method_used

    return selected


def summarize_run(
    records: Sequence[ClaimRecord],
    mode: str,
    dataset: str,
    method: str,
    alpha: float,
    bootstrap_samples: int = 1000,
    bootstrap_seed: int = 0,
) -> Dict:
    metrics = compute_metrics(records)
    metrics["fdr_ci"] = bootstrap_ci(records, "fdr", samples=bootstrap_samples, seed=bootstrap_seed)
    metrics.update(
        {
            "mode": mode,
            "dataset": dataset,
            "method": method,
            "alpha": alpha,
        }
    )
    return metrics


def clone_with_acceptance(records: Iterable[ClaimRecord], accepted: Iterable[bool], method: str) -> List[ClaimRecord]:
    cloned = [ClaimRecord.from_dict(r.to_dict()) for r in records]
    for record, keep in zip(cloned, accepted):
        record.accepted = bool(keep)
        record.method = method
    return cloned


def _require_score(record: ClaimRecord) -> float:
    if record.score is None:
        raise ValueError(f"Missing score for record {record.id}")
    return float(record.score)


def _require_label(record: ClaimRecord) -> bool:
    if record.supported is None:
        raise ValueError(f"Missing supported label for record {record.id}")
    return bool(record.supported)
