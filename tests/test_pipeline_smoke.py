from citeguard.io import load_claims
from citeguard.pipeline import run_citeguard_records
from citeguard.scoring import MockScorer, assign_scores


def test_smoke_pipeline_runs():
    records = assign_scores(load_claims("data/smoke/claims.jsonl"), MockScorer())
    # The toy fixture has only six null calibration examples, so the minimum
    # possible conformal p-value is 1/7.  Use a relaxed alpha here to exercise
    # the positive-selection path while keeping the production default at 0.10.
    selected = run_citeguard_records(records, alpha=0.30, method="bh", calibration_size=6)
    assert selected
    assert all(record.p_value is not None for record in selected)
    assert any(record.accepted for record in selected)
