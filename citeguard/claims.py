"""Deterministic claim extraction approximating the paper protocol."""

from __future__ import annotations

import re
from typing import List

SPLIT_RE = re.compile(r"(?<=[.!?])\s+|;\s+")
CITATION_RE = re.compile(r"\[[^\]]*\]|\([A-Za-z]+ et al\.,? \d{4}\)")
CONNECTIVE_RE = re.compile(r"^\s*(and|but|or|while|whereas)\b", re.I)
VERBISH_RE = re.compile(r"\b(is|are|was|were|has|have|had|built|born|died|won|founded|located|contains|includes)\b", re.I)
ENTITY_OR_NUMBER_RE = re.compile(r"\b([A-Z][a-z]+|\d+(?:\.\d+)?)\b")


def extract_claims(text: str, min_tokens: int = 5) -> List[str]:
    """Split generated text into reproducible sentence-level claims."""

    normalized = CITATION_RE.sub("", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return []

    fragments: List[str] = []
    for sentence in SPLIT_RE.split(normalized):
        sentence = sentence.strip(" \t\n\r")
        if not sentence:
            continue
        fragments.extend(_split_coordination(sentence))

    claims: List[str] = []
    for fragment in fragments:
        fragment = fragment.strip(" ,")
        if not fragment:
            continue
        tokens = fragment.split()
        keep_short = ENTITY_OR_NUMBER_RE.search(fragment) is not None
        if len(tokens) < min_tokens and not keep_short:
            continue
        if claims and CONNECTIVE_RE.search(fragment):
            claims[-1] = f"{claims[-1]} {fragment}"
        else:
            claims.append(fragment)
    return claims


def _split_coordination(sentence: str) -> List[str]:
    parts = re.split(r"\s+(?:and|but)\s+", sentence)
    if len(parts) <= 1:
        return [sentence]
    if all(VERBISH_RE.search(part) or ENTITY_OR_NUMBER_RE.search(part) for part in parts):
        return parts
    return [sentence]
