from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import load_claims, load_config, write_json
from citeguard.pipeline import run_citeguard_records, summarize_run
from citeguard.schema import ClaimRecord
from citeguard.scoring import assign_scores, make_scorer


def perturb(records: list[ClaimRecord]) -> list[ClaimRecord]:
    perturbed = [ClaimRecord.from_dict(r.to_dict()) for r in records]
    first_by_answer = {}
    for record in sorted(perturbed, key=lambda r: (r.answer_id, r.claim_index)):
        first_by_answer.setdefault(record.answer_id, record)
    for record in first_by_answer.values():
        record.claim = record.claim.replace("Eiffel Tower", "Berlin Tower").replace("Python", "Ruby").replace("Marie Curie", "Ada Lovelace")
        record.supported = False
        if record.score is not None:
            record.score = min(float(record.score), 0.25)
    return perturbed


def run(config_path: str) -> dict:
    config = load_config(config_path)
    records = assign_scores(load_claims(config["input_path"]), make_scorer(config.get("scorer", {"type": "mock"})))
    records = perturb(records)
    alpha = float(config.get("experiment", {}).get("alpha", 0.10))
    summaries = {}
    for method in ["bh", "by", "adaptive"]:
        selected = run_citeguard_records(
            records,
            alpha=alpha,
            method=method,
            calibration_size=config.get("calibration", {}).get("unsupported_size"),
            calibration_seed=int(config.get("calibration", {}).get("seed", 0)),
            adaptive_config=config.get("adaptive", {}),
        )
        summaries[method] = summarize_run(
            selected,
            mode=config.get("mode", "unknown"),
            dataset=config.get("dataset", "unknown"),
            method=method,
            alpha=alpha,
            bootstrap_samples=int(config.get("experiment", {}).get("bootstrap_samples", 1000)),
            bootstrap_seed=int(config.get("experiment", {}).get("bootstrap_seed", 0)),
        )
    output = Path(config["output_dir"]) / "avalanche.json"
    write_json(output, {"avalanche": summaries})
    print(f"Wrote avalanche stress test to {output}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic avalanche stress test.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
