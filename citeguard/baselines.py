"""Baseline selectors used in the reproduction scripts."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from citeguard.metrics import compute_metrics
from citeguard.pipeline import clone_with_acceptance
from citeguard.schema import ClaimRecord


def vanilla_rag(records: Sequence[ClaimRecord]) -> List[ClaimRecord]:
    return clone_with_acceptance(records, [True] * len(records), "vanilla_rag")


def heuristic_filter(records: Sequence[ClaimRecord], threshold: float | None = None) -> List[ClaimRecord]:
    values = [r.retrieval_score if r.retrieval_score is not None else r.score for r in records]
    numeric = [float(v) for v in values if v is not None]
    if threshold is None:
        threshold = float(np.quantile(numeric, 0.15)) if numeric else 0.0
    accepted = [(v is not None and float(v) >= threshold) for v in values]
    return clone_with_acceptance(records, accepted, "heuristic_filter")


def selective_prediction(records: Sequence[ClaimRecord], entropy_threshold: float | None = None) -> List[ClaimRecord]:
    entropies = [r.entropy if r.entropy is not None else 1.0 - float(r.score or 0.0) for r in records]
    if entropy_threshold is None:
        entropy_threshold = float(np.quantile(entropies, 0.85))
    accepted = [float(e) <= entropy_threshold for e in entropies]
    return clone_with_acceptance(records, accepted, "selective_prediction")


def calibrated_threshold(records: Sequence[ClaimRecord], score_threshold: float | None = None) -> List[ClaimRecord]:
    scores = [float(r.score or 0.0) for r in records]
    if score_threshold is None:
        score_threshold = float(np.quantile(scores, 0.15))
    accepted = [score >= score_threshold for score in scores]
    return clone_with_acceptance(records, accepted, "calibrated_threshold")


def rcps_like(records: Sequence[ClaimRecord], alpha: float = 0.10) -> List[ClaimRecord]:
    """Validation-tuned score threshold that approximates RCPS behavior."""

    scores = np.asarray([float(r.score or 0.0) for r in records])
    labels = np.asarray([bool(r.supported) if r.supported is not None else False for r in records])
    candidates = np.unique(scores)
    best_threshold = float(np.max(scores) + 1.0)
    for threshold in candidates:
        keep = scores >= threshold
        if not np.any(keep):
            continue
        risk = float(np.mean(~labels[keep]))
        if risk <= alpha:
            best_threshold = float(threshold)
            break
    accepted = [float(r.score or 0.0) >= best_threshold for r in records]
    return clone_with_acceptance(records, accepted, "rcps_like")


def run_all_baselines(records: Sequence[ClaimRecord], alpha: float = 0.10) -> Dict[str, List[ClaimRecord]]:
    return {
        "vanilla_rag": vanilla_rag(records),
        "heuristic_filter": heuristic_filter(records),
        "selective_prediction": selective_prediction(records),
        "calibrated_threshold": calibrated_threshold(records),
        "rcps_like": rcps_like(records, alpha=alpha),
    }


def summarize_baselines(records: Sequence[ClaimRecord], alpha: float = 0.10) -> Dict[str, Dict]:
    return {name: compute_metrics(selected) for name, selected in run_all_baselines(records, alpha=alpha).items()}
