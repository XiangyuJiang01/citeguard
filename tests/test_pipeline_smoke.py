from citeguard.io import load_claims
from citeguard.pipeline import run_citeguard_records
from citeguard.scoring import MockScorer, assign_scores


def test_smoke_pipeline_runs():
    records = assign_scores(load_claims("data/smoke/claims.jsonl"), MockScorer())
    selected = run_citeguard_records(records, alpha=0.10, method="bh", calibration_size=6)
    assert selected
    assert all(record.p_value is not None for record in selected)
    assert any(record.accepted for record in selected)
