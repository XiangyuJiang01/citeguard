"""Prepare a 1000-question NQ subset from lucadiliello/naturalquestionsshortqa.

Each output row carries: id, question, gold_passage (HTML markers stripped),
gold_answers (list of strings).  Downstream LLM steps (generate, extract,
verify, judge) read this file.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset


HTML_MARKER_RE = re.compile(r"</?(?:P|Li|H[1-6]|Tr|Td|Th|Ul|Ol|Table|Tbody|Thead)>", flags=re.IGNORECASE)


def clean_passage(text: str) -> str:
    text = HTML_MARKER_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-context-chars", type=int, default=4000, help="Cap passage length to keep prompts cheap")
    args = parser.parse_args()

    # Default to the HF mirror used during development so the script works
    # out-of-the-box from mainland China; users elsewhere can override with
    # HF_ENDPOINT before running.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    ds = load_dataset("lucadiliello/naturalquestionsshortqa", split="validation")
    print(f"loaded {len(ds)} rows from validation")

    rng = random.Random(args.seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    out_rows = []
    for i in indices:
        row = ds[i]
        ctx = (row.get("context") or "").strip()
        ans = [a.strip() for a in (row.get("answers") or []) if a and a.strip()]
        q = (row.get("question") or "").strip()
        if not ctx or not ans or not q:
            continue
        clean = clean_passage(ctx)
        if len(clean) < 30:
            continue
        if len(clean) > args.max_context_chars:
            clean = clean[: args.max_context_chars] + " [truncated]"
        out_rows.append({
            "id": row.get("key") or f"nq-{i}",
            "question": q,
            "gold_passage": clean,
            "gold_answers": ans,
        })
        if len(out_rows) >= args.n:
            break

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    avg_len = sum(len(r["gold_passage"]) for r in out_rows) / len(out_rows)
    print(f"wrote {len(out_rows)} rows to {out_path}  avg_passage_chars={avg_len:.0f}")


if __name__ == "__main__":
    main()
