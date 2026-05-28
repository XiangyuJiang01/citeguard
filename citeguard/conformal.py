"""Conformal p-values for the unsupported-claim null."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np


def conformal_p_value(score: float, unsupported_scores: Sequence[float]) -> float:
    """Return the conformal p-value for the null hypothesis "unsupported".

    Larger scores mean stronger evidence support. Under the unsupported null,
    a very large score should be rare, so the p-value is the upper-tail rank
    among unsupported calibration scores with the usual +1 finite-sample
    correction.
    """

    if len(unsupported_scores) == 0:
        raise ValueError("unsupported_scores must be non-empty")
    cal = np.asarray(unsupported_scores, dtype=float)
    return float((1 + np.sum(cal >= float(score))) / (len(cal) + 1))


def conformal_p_values(scores: Iterable[float], unsupported_scores: Sequence[float]) -> List[float]:
    return [conformal_p_value(score, unsupported_scores) for score in scores]


def calibration_null_scores(scores: Sequence[float], labels: Sequence[bool], size: int | None = None, seed: int = 0) -> List[float]:
    """Extract unsupported calibration scores, optionally subsampling."""

    null_scores = [float(score) for score, supported in zip(scores, labels) if supported is False]
    if not null_scores:
        raise ValueError("No unsupported calibration examples are available")
    if size is None or size >= len(null_scores):
        return null_scores
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(null_scores), size=size, replace=False)
    return [null_scores[int(i)] for i in idx]
