"""False-discovery-rate selection procedures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional

import numpy as np

FDRMethod = Literal["bh", "by", "adaptive"]


@dataclass
class FDRResult:
    accepted: List[bool]
    threshold: Optional[float]
    method_used: str
    num_tests: int
    num_accepted: int


def correction_factor(m: int, method: str) -> float:
    if m <= 0:
        return 1.0
    method = method.lower()
    if method == "bh":
        return 1.0
    if method == "by":
        return float(np.sum(1.0 / np.arange(1, m + 1)))
    raise ValueError(f"Unknown FDR correction method: {method}")


def fdr_select(p_values: Iterable[float], alpha: float, method: str = "bh") -> FDRResult:
    """Apply BH or BY to p-values and return the accepted discoveries."""

    pvals = np.asarray(list(p_values), dtype=float)
    if pvals.ndim != 1:
        raise ValueError("p_values must be one-dimensional")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if len(pvals) == 0:
        return FDRResult([], None, method.lower(), 0, 0)
    if np.any((pvals < 0) | (pvals > 1)):
        raise ValueError("p-values must lie in [0, 1]")

    method = method.lower()
    c_m = correction_factor(len(pvals), method)
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    ranks = np.arange(1, len(pvals) + 1)
    cutoffs = ranks / len(pvals) * alpha / c_m
    valid = np.where(sorted_p <= cutoffs)[0]

    accepted = np.zeros(len(pvals), dtype=bool)
    threshold: Optional[float] = None
    if len(valid) > 0:
        k = int(valid[-1])
        threshold = float(sorted_p[k])
        accepted[pvals <= threshold] = True
    return FDRResult(
        accepted=accepted.tolist(),
        threshold=threshold,
        method_used=method,
        num_tests=len(pvals),
        num_accepted=int(accepted.sum()),
    )


def adaptive_method(
    p_values: Iterable[float],
    scores: Iterable[float] | None = None,
    lead_threshold: float | None = None,
    top2_gap: float = 0.05,
) -> str:
    """Choose BH or BY using the paper's lightweight dependence proxies."""

    pvals = sorted(float(p) for p in p_values)
    if scores is not None and lead_threshold is not None:
        scores_list = list(scores)
        if scores_list and float(scores_list[0]) < float(lead_threshold):
            return "by"
    if len(pvals) >= 2 and abs(pvals[1] - pvals[0]) < top2_gap:
        return "by"
    return "bh"


def adaptive_fdr_select(
    p_values: Iterable[float],
    alpha: float,
    scores: Iterable[float] | None = None,
    lead_threshold: float | None = None,
    top2_gap: float = 0.05,
) -> FDRResult:
    method = adaptive_method(p_values, scores=scores, lead_threshold=lead_threshold, top2_gap=top2_gap)
    result = fdr_select(p_values, alpha=alpha, method=method)
    result.method_used = f"adaptive:{method}"
    return result
