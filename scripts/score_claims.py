"""Score claim-evidence pairs with a HuggingFace NLI cross-encoder and write
the result to a new JSONL with a populated `score` field.

Default model is `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`,
which is a 3-way NLI fine-tune that includes FEVER in its training mixture.
It mirrors the paper's "DeBERTa-v3-large fine-tuned on FEVER" without us
needing to retrain.

Convention: tokenizer input order matches pietrolesci/nli_fever, i.e.
    [CLS] premise=claim [SEP] hypothesis=evidence [SEP]
The recorded score is the entailment logit (higher = more support).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Iterable, List

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import read_jsonl, write_jsonl


def find_entailment_idx(id2label: dict) -> int:
    for idx, label in id2label.items():
        if "entail" in str(label).lower():
            return int(idx)
    raise ValueError(f"Could not locate entailment label in id2label: {id2label}")


def iter_batches(rows: List[dict], size: int) -> Iterable[List[dict]]:
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score (claim, evidence) pairs with a NLI cross-encoder.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true", help="Use float16 inference (default off)")
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N rows (debug)")
    args = parser.parse_args()

    # Default to the HF mirror used during development so the script works
    # out-of-the-box from mainland China; users elsewhere can override with
    # HF_ENDPOINT before running.
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = read_jsonl(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]
    print(f"loaded {len(rows)} rows from {args.input}")

    print(f"loading model {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    id2label = getattr(model.config, "id2label", {})
    ent_idx = find_entailment_idx(id2label)
    print(f"id2label = {id2label}; entailment index = {ent_idx}")

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    model.to(device)
    model.eval()
    if args.fp16 and device.type == "cuda":
        model = model.half()

    t0 = time.time()
    n = len(rows)
    out_rows: List[dict] = []
    with torch.inference_mode():
        for k, batch in enumerate(iter_batches(rows, args.batch_size)):
            claims = [r["claim"] for r in batch]
            evidence = [" ".join(r["evidence"]) if isinstance(r["evidence"], list) else str(r["evidence"]) for r in batch]
            encoded = tokenizer(
                claims,
                evidence,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            ent_logit = logits[:, ent_idx].float().detach().cpu().numpy()
            for r, score in zip(batch, ent_logit):
                rec = dict(r)
                rec["score"] = float(score)
                out_rows.append(rec)
            done = (k + 1) * args.batch_size
            if (k + 1) % 50 == 0 or done >= n:
                elapsed = time.time() - t0
                eta = elapsed / max(1, done) * (n - done)
                print(f"  scored {min(done, n)}/{n}  elapsed {elapsed:.0f}s  ETA {eta:.0f}s")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, out_rows)
    scores = np.asarray([r["score"] for r in out_rows], dtype=float)
    print(
        f"\nWrote {len(out_rows)} scored rows to {out_path}\n"
        f"score min={scores.min():.3f}  max={scores.max():.3f}  mean={scores.mean():.3f}  std={scores.std():.3f}"
    )


if __name__ == "__main__":
    main()
