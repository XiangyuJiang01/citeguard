from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from _bootstrap import add_repo_root

add_repo_root()

from citeguard.conformal import conformal_p_values
from citeguard.io import load_claims, load_config, write_json
from citeguard.pipeline import compute_null_scores, group_by_answer, split_calibration_test
from citeguard.scoring import assign_scores, make_scorer


def run(config_path: str) -> dict:
    config = load_config(config_path)
    records = assign_scores(load_claims(config["input_path"]), make_scorer(config.get("scorer", {"type": "mock"})))
    cal, test = split_calibration_test(records)
    null_scores = compute_null_scores(cal, config.get("calibration", {}).get("unsupported_size"), int(config.get("calibration", {}).get("seed", 0)))

    correlations = []
    for answer_records in group_by_answer(test).values():
        if len(answer_records) < 2:
            continue
        pvals = conformal_p_values([float(r.score or 0.0) for r in answer_records], null_scores)
        for a, b in combinations(pvals, 2):
            correlations.append(1.0 - abs(a - b))

    arr = np.asarray(correlations, dtype=float)
    summary = {
        "count": int(len(arr)),
        "median_proxy": float(np.median(arr)) if len(arr) else 0.0,
        "p90_proxy": float(np.quantile(arr, 0.90)) if len(arr) else 0.0,
        "p95_proxy": float(np.quantile(arr, 0.95)) if len(arr) else 0.0,
        "max_proxy": float(np.max(arr)) if len(arr) else 0.0,
        "note": "For small smoke data this is a proximity proxy, not a population correlation estimate.",
    }
    output = Path(config["output_dir"]) / "dependency.json"
    write_json(output, summary)
    print(f"Wrote dependency diagnostics to {output}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run claim-dependence diagnostics.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
