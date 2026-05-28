from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.io import load_claims, load_config, write_json
from citeguard.pipeline import run_citeguard_records, summarize_run
from citeguard.scoring import assign_scores, make_scorer


def run(config_path: str) -> dict:
    config = load_config(config_path)
    records = assign_scores(load_claims(config["input_path"]), make_scorer(config.get("scorer", {"type": "mock"})))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for alpha in config.get("experiment", {}).get("alphas", [0.10]):
        for method in config.get("experiment", {}).get("methods", ["bh", "by"]):
            selected = run_citeguard_records(
                records,
                alpha=float(alpha),
                method=method,
                calibration_size=config.get("calibration", {}).get("unsupported_size"),
                calibration_seed=int(config.get("calibration", {}).get("seed", 0)),
                adaptive_config=config.get("adaptive", {}),
            )
            row = summarize_run(
                selected,
                mode=config.get("mode", "unknown"),
                dataset=config.get("dataset", "unknown"),
                method=method,
                alpha=float(alpha),
                bootstrap_samples=int(config.get("experiment", {}).get("bootstrap_samples", 1000)),
                bootstrap_seed=int(config.get("experiment", {}).get("bootstrap_seed", 0)),
            )
            rows.append(row)
    result = {"mode": config.get("mode"), "dataset": config.get("dataset"), "alpha_sweep": rows}
    write_json(output_dir / "alpha_sweep.json", result)
    print(f"Wrote alpha sweep to {output_dir / 'alpha_sweep.json'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run alpha sweep for CiteGuard.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
