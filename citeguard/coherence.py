"""Lightweight coherence checks after claim-level filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List

from citeguard.schema import ClaimRecord

PRONOUN_RE = re.compile(r"\b(it|they|them|this|that|these|those|he|she|his|her|their)\b", re.I)
DISCOURSE_RE = re.compile(r"^\s*(therefore|thus|as a result|consequently|so)\b", re.I)
QUALIFIER_RE = re.compile(r"\b(only|except|unless|when|if|provided that|in cases where)\b", re.I)


@dataclass
class CoherenceFlag:
    claim_id: str
    issue: str
    detail: str


def flag_coherence_issues(records: Iterable[ClaimRecord]) -> List[CoherenceFlag]:
    """Flag accepted claims that may have become incoherent after filtering."""

    sorted_records = sorted(records, key=lambda r: (r.answer_id, r.claim_index))
    by_answer: Dict[str, List[ClaimRecord]] = {}
    for record in sorted_records:
        by_answer.setdefault(record.answer_id, []).append(record)

    flags: List[CoherenceFlag] = []
    for answer_records in by_answer.values():
        rejected_indices = {r.claim_index for r in answer_records if not r.accepted}
        for record in answer_records:
            if not record.accepted:
                continue
            previous_rejected = any(idx < record.claim_index for idx in rejected_indices)
            if previous_rejected and PRONOUN_RE.search(record.claim):
                flags.append(CoherenceFlag(record.id, "dangling_reference", "accepted claim contains a pronoun after a rejected antecedent"))
            if previous_rejected and DISCOURSE_RE.search(record.claim):
                flags.append(CoherenceFlag(record.id, "orphaned_conclusion", "accepted claim starts with a discourse marker after a rejected premise"))
            previous = [r for r in answer_records if r.claim_index < record.claim_index and not r.accepted]
            if any(QUALIFIER_RE.search(r.claim) for r in previous):
                flags.append(CoherenceFlag(record.id, "missing_qualifier", "a rejected earlier claim may have supplied a necessary qualifier"))
    return flags


def apply_conservative_filter(records: Iterable[ClaimRecord]) -> List[ClaimRecord]:
    """Reject all accepted claims flagged by the heuristic coherence checker."""

    records_list = list(records)
    flagged_ids = {flag.claim_id for flag in flag_coherence_issues(records_list)}
    filtered = []
    for record in records_list:
        if record.id in flagged_ids:
            record = ClaimRecord.from_dict(record.to_dict())
            record.accepted = False
        filtered.append(record)
    return filtered
