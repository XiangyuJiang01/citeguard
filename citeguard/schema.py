"""Shared data structures for CiteGuard experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ClaimRecord:
    """One claim-evidence example in the unified reproduction schema."""

    id: str
    query_id: str
    answer_id: str
    claim_index: int
    query: str
    claim: str
    evidence: List[str]
    supported: Optional[bool] = None
    score: Optional[float] = None
    retrieval_score: Optional[float] = None
    entropy: Optional[float] = None
    gold_answer: Optional[str] = None
    split: str = "test"
    accepted: Optional[bool] = None
    p_value: Optional[float] = None
    method: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "ClaimRecord":
        known = {
            "id",
            "query_id",
            "answer_id",
            "claim_index",
            "query",
            "claim",
            "evidence",
            "supported",
            "score",
            "retrieval_score",
            "entropy",
            "gold_answer",
            "split",
            "accepted",
            "p_value",
            "method",
            "metadata",
        }
        metadata = dict(row.get("metadata") or {})
        for key, value in row.items():
            if key not in known:
                metadata[key] = value
        return cls(
            id=str(row["id"]),
            query_id=str(row.get("query_id", row.get("answer_id", row["id"]))),
            answer_id=str(row.get("answer_id", row.get("query_id", row["id"]))),
            claim_index=int(row.get("claim_index", 0)),
            query=str(row.get("query", "")),
            claim=str(row["claim"]),
            evidence=list(row.get("evidence", [])),
            supported=row.get("supported"),
            score=_optional_float(row.get("score")),
            retrieval_score=_optional_float(row.get("retrieval_score")),
            entropy=_optional_float(row.get("entropy")),
            gold_answer=row.get("gold_answer"),
            split=str(row.get("split", "test")),
            accepted=row.get("accepted"),
            p_value=_optional_float(row.get("p_value")),
            method=row.get("method"),
            metadata=metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "query_id": self.query_id,
            "answer_id": self.answer_id,
            "claim_index": self.claim_index,
            "query": self.query,
            "claim": self.claim,
            "evidence": self.evidence,
            "supported": self.supported,
            "score": self.score,
            "retrieval_score": self.retrieval_score,
            "entropy": self.entropy,
            "gold_answer": self.gold_answer,
            "split": self.split,
            "accepted": self.accepted,
            "p_value": self.p_value,
            "method": self.method,
            "metadata": self.metadata,
        }


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)
