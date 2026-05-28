"""Prepare FEVER claim-evidence JSONL from pietrolesci/nli_fever (HuggingFace).

The original `fever` dataset on the Hub ships evidence as Wikipedia pointers
without text, which is unusable for an NLI verifier without separately fetching
the FEVER wiki dump.  pietrolesci/nli_fever resolves the same FEVER (claim,
gold_label) pairs against text passages and tags each row with a 3-way NLI
label, so a single load gives us claim+evidence text+label.

Field mapping in pietrolesci/nli_fever (verified manually):
    premise           -> claim text (short factual statement)
    hypothesis        -> evidence text (Wikipedia paragraph)
    fever_gold_label  -> SUPPORTS / REFUTES / NOT ENOUGH INFO
    label             -> 0=entailment, 1=neutral, 2=contradiction (for NEI = 1)

We follow the paper:
    test          := dev split, filter to SUPPORTS+REFUTES (drop NEI)
    calibration   := train split REFUTES only (the unsupported null Y=0)

Each train REFUTES row is emitted with split="calibration" so downstream
sampling of `n=2000` per seed remains a single line of code in the pipeline.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import write_jsonl


HF_DATASET = "pietrolesci/nli_fever"

GOLD_TO_SUPPORTED = {
    "SUPPORTS": True,
    "REFUTES": False,
    # NEI rows are dropped from test, but we keep this for possible robustness experiments
    "NOT ENOUGH INFO": None,
}


def iter_rows(split: str, *, max_rows: int | None = None) -> Iterator[Dict[str, Any]]:
    from datasets import load_dataset

    print(f"loading {HF_DATASET} split={split} ...")
    ds = load_dataset(HF_DATASET, split=split)
    n = len(ds)
    if max_rows is not None:
        n = min(n, max_rows)
        ds = ds.select(range(n))
    for idx, row in enumerate(ds):
        gold = row.get("fever_gold_label")
        supported = GOLD_TO_SUPPORTED.get(gold)
        yield {
            "raw_index": idx,
            "fid": row.get("fid"),
            "claim": row.get("premise"),
            "evidence": row.get("hypothesis"),
            "fever_gold_label": gold,
            "supported": supported,
        }


def make_test_records(rows: Iterable[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    for row in rows:
        if row["supported"] is None:
            # drop NEI from test
            continue
        rid = f"fever-dev-{row['raw_index']}"
        yield {
            "id": rid,
            "query_id": rid,
            "answer_id": rid,
            "claim_index": 0,
            "query": row["claim"],
            "claim": row["claim"],
            "evidence": [row["evidence"]],
            "supported": bool(row["supported"]),
            "fever_gold_label": row["fever_gold_label"],
            "split": "test",
        }


def make_calibration_records(rows: Iterable[Dict[str, Any]], max_per_label: int | None = None) -> Iterator[Dict[str, Any]]:
    """Emit train REFUTES rows tagged split=calibration; SUPPORTS rows are
    skipped (the conformal null is "unsupported" so we only need Y=0 cases)."""
    refutes_count = 0
    for row in rows:
        if row["supported"] is not False:
            continue
        if max_per_label is not None and refutes_count >= max_per_label:
            break
        rid = f"fever-train-refutes-{row['raw_index']}"
        yield {
            "id": rid,
            "query_id": rid,
            "answer_id": rid,
            "claim_index": 0,
            "query": row["claim"],
            "claim": row["claim"],
            "evidence": [row["evidence"]],
            "supported": False,
            "fever_gold_label": row["fever_gold_label"],
            "split": "calibration",
        }
        refutes_count += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FEVER unified JSONL from pietrolesci/nli_fever.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-test", type=int, default=None, help="Cap the dev test set (default = all)")
    parser.add_argument("--max-calibration", type=int, default=20000, help="Cap REFUTES rows kept for calibration sampling (default 20k; 2000 is sampled per seed downstream)")
    args = parser.parse_args()

    # Default to the HF mirror used during development so the script works
    # out-of-the-box from mainland China; users elsewhere can override with
    # HF_ENDPOINT before running.
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    test_rows = list(make_test_records(iter_rows("dev", max_rows=args.max_test)))
    cal_rows = list(make_calibration_records(iter_rows("train"), max_per_label=args.max_calibration))

    print(f"test (SUPPORTS+REFUTES from dev) = {len(test_rows)}")
    n_supported = sum(1 for r in test_rows if r["supported"])
    print(f"  supports={n_supported}  refutes={len(test_rows) - n_supported}")
    print(f"calibration (REFUTES from train, max={args.max_calibration}) = {len(cal_rows)}")

    write_jsonl(out_path, cal_rows + test_rows)
    print(f"Wrote {len(cal_rows) + len(test_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
