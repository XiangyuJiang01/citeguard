"""Claim-evidence scoring adapters."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

import numpy as np

from citeguard.schema import ClaimRecord


class ClaimScorer(ABC):
    @abstractmethod
    def score(self, records: Sequence[ClaimRecord]) -> List[float]:
        raise NotImplementedError


class MockScorer(ClaimScorer):
    """Deterministic scorer for smoke tests.

    If a record already has `score`, that value is used. Otherwise a stable
    lexical-overlap score is computed.
    """

    def score(self, records: Sequence[ClaimRecord]) -> List[float]:
        values = []
        for record in records:
            if record.score is not None:
                values.append(float(record.score))
            else:
                values.append(_lexical_overlap(record.claim, " ".join(record.evidence)))
        return values


class TransformerNLIScorer(ClaimScorer):
    """Cross-encoder NLI scorer using a HuggingFace sequence classifier."""

    def __init__(self, model_name_or_path: str, batch_size: int = 16, max_length: int = 320, entailment_label: str = "ENTAILMENT"):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Install torch and transformers to use TransformerNLIScorer.") from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        self.model.eval()
        self.batch_size = batch_size
        self.max_length = max_length
        id2label = getattr(self.model.config, "id2label", {})
        self.entailment_idx = _find_entailment_index(id2label, entailment_label)

    def score(self, records: Sequence[ClaimRecord]) -> List[float]:
        scores: List[float] = []
        for start in range(0, len(records), self.batch_size):
            batch = records[start : start + self.batch_size]
            claims = [r.claim for r in batch]
            evidence = [" ".join(r.evidence) for r in batch]
            inputs = self.tokenizer(
                claims,
                evidence,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            with self.torch.no_grad():
                logits = self.model(**inputs).logits
            scores.extend(logits[:, self.entailment_idx].detach().cpu().numpy().astype(float).tolist())
        return scores


def make_scorer(config: dict) -> ClaimScorer:
    scorer_type = str(config.get("type", "mock")).lower()
    if scorer_type == "mock":
        return MockScorer()
    if scorer_type in {"deberta", "true_t5", "transformer"}:
        return TransformerNLIScorer(
            model_name_or_path=config["model_name_or_path"],
            batch_size=int(config.get("batch_size", 16)),
            max_length=int(config.get("max_length", 320)),
        )
    raise ValueError(f"Unknown scorer type: {scorer_type}")


class MockRetriever:
    def retrieve(self, query: str, claim: str, k: int = 5) -> List[str]:
        digest = hashlib.md5(f"{query} {claim}".encode("utf-8")).hexdigest()[:8]
        return [f"Mock passage {digest}: {query} {claim}"][:k]


class MockGenerator:
    def generate(self, query: str) -> str:
        return f"{query} This is a deterministic mock answer."


def assign_scores(records: Iterable[ClaimRecord], scorer: ClaimScorer) -> List[ClaimRecord]:
    records_list = [ClaimRecord.from_dict(record.to_dict()) for record in records]
    scores = scorer.score(records_list)
    for record, score in zip(records_list, scores):
        record.score = float(score)
    return records_list


def _lexical_overlap(claim: str, evidence: str) -> float:
    claim_tokens = {token.lower() for token in claim.split() if token.strip()}
    evidence_tokens = {token.lower() for token in evidence.split() if token.strip()}
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & evidence_tokens) / len(claim_tokens)


def _find_entailment_index(id2label: dict, entailment_label: str) -> int:
    target = entailment_label.lower()
    for idx, label in id2label.items():
        if str(label).lower() == target or "entail" in str(label).lower():
            return int(idx)
    labels = list(id2label.values())
    if len(labels) == 3:
        return 2
    return int(np.argmax([1]))
