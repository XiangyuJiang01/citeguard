from citeguard.coherence import flag_coherence_issues
from citeguard.metrics import compute_metrics
from citeguard.schema import ClaimRecord


def _record(idx, supported, accepted, claim="A claim."):
    return ClaimRecord(
        id=f"r{idx}",
        query_id="q",
        answer_id="a",
        claim_index=idx,
        query="q",
        claim=claim,
        evidence=["e"],
        supported=supported,
        accepted=accepted,
    )


def test_compute_metrics():
    records = [_record(0, True, True), _record(1, False, True), _record(2, True, False)]
    metrics = compute_metrics(records)
    assert metrics["accepted"] == 2
    assert metrics["false_discoveries"] == 1
    assert metrics["fdr"] == 0.5
    assert metrics["coverage"] == 0.5


def test_coherence_flags_dangling_reference():
    records = [
        _record(0, False, False, "The Eiffel Tower is located in Berlin."),
        _record(1, True, True, "It was completed in 1889."),
    ]
    flags = flag_coherence_issues(records)
    assert any(flag.issue == "dangling_reference" for flag in flags)
