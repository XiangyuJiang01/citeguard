from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import load_claims, load_config, write_claims, write_json
from citeguard.pipeline import run_citeguard_records, summarize_run
from citeguard.scoring import assign_scores, make_scorer


def run(config_path: str) -> dict:
    config = load_config(config_path)
    records = load_claims(config["input_path"])
    scorer = make_scorer(config.get("scorer", {"type": "mock"}))
    records = assign_scores(records, scorer)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    write_claims(output_dir / "scored_claims.jsonl", records)

    alpha = float(config.get("experiment", {}).get("alpha", 0.10))
    methods = config.get("experiment", {}).get("methods", ["bh", "by"])
    summaries = {}
    for method in methods:
        selected = run_citeguard_records(
            records,
            alpha=alpha,
            method=method,
            calibration_size=config.get("calibration", {}).get("unsupported_size"),
            calibration_seed=int(config.get("calibration", {}).get("seed", 0)),
            adaptive_config=config.get("adaptive", {}),
        )
        method_dir = output_dir / method
        write_claims(method_dir / "selected_claims.jsonl", selected)
        summaries[method] = summarize_run(
            selected,
            mode=config.get("mode", "unknown"),
            dataset=config.get("dataset", "unknown"),
            method=method,
            alpha=alpha,
            bootstrap_samples=int(config.get("experiment", {}).get("bootstrap_samples", 1000)),
            bootstrap_seed=int(config.get("experiment", {}).get("bootstrap_seed", 0)),
        )

    result = {
        "mode": config.get("mode", "unknown"),
        "dataset": config.get("dataset", "unknown"),
        "alpha": alpha,
        "citeguard": summaries,
    }
    write_json(output_dir / "metrics.json", result)
    print(f"Wrote CiteGuard results to {output_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CiteGuard conformal FDR selection.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
