from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.baselines import run_all_baselines
from citeguard.io import load_claims, load_config, read_json, write_claims, write_json
from citeguard.metrics import bootstrap_ci, compute_metrics
from citeguard.pipeline import split_calibration_test
from citeguard.scoring import assign_scores, make_scorer


def run(config_path: str) -> dict:
    config = load_config(config_path)
    records = load_claims(config["input_path"])
    records = assign_scores(records, make_scorer(config.get("scorer", {"type": "mock"})))
    _, test_records = split_calibration_test(records)

    output_dir = Path(config["output_dir"])
    baseline_dir = output_dir / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(config.get("experiment", {}).get("alpha", 0.10))
    summaries = {}
    for name, selected in run_all_baselines(test_records, alpha=alpha).items():
        write_claims(baseline_dir / f"{name}.jsonl", selected)
        metrics = compute_metrics(selected)
        metrics["fdr_ci"] = bootstrap_ci(
            selected,
            "fdr",
            samples=int(config.get("experiment", {}).get("bootstrap_samples", 1000)),
            seed=int(config.get("experiment", {}).get("bootstrap_seed", 0)),
        )
        metrics.update({"mode": config.get("mode", "unknown"), "dataset": config.get("dataset", "unknown"), "method": name, "alpha": alpha})
        summaries[name] = metrics

    metrics_path = output_dir / "metrics.json"
    result = read_json(metrics_path) if metrics_path.exists() else {"mode": config.get("mode"), "dataset": config.get("dataset"), "alpha": alpha}
    result["baselines"] = summaries
    write_json(metrics_path, result)
    print(f"Wrote baseline results to {baseline_dir}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline selectors.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
