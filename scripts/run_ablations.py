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
    alpha = float(config.get("experiment", {}).get("alpha", 0.10))
    default_size = int(config.get("calibration", {}).get("unsupported_size", 2000))
    sizes = sorted(set([max(1, default_size // 4), max(1, default_size // 2), default_size]))

    rows = []
    for size in sizes:
        selected = run_citeguard_records(records, alpha=alpha, method="bh", calibration_size=size, calibration_seed=int(config.get("calibration", {}).get("seed", 0)))
        row = summarize_run(
            selected,
            mode=config.get("mode", "unknown"),
            dataset=config.get("dataset", "unknown"),
            method=f"bh_n{size}",
            alpha=alpha,
            bootstrap_samples=int(config.get("experiment", {}).get("bootstrap_samples", 1000)),
            bootstrap_seed=int(config.get("experiment", {}).get("bootstrap_seed", 0)),
        )
        row["calibration_size"] = size
        rows.append(row)

    output = Path(config["output_dir"]) / "ablations.json"
    write_json(output, {"calibration_size": rows})
    print(f"Wrote ablations to {output}")
    return {"calibration_size": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CiteGuard ablations.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
