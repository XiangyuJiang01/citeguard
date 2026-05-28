from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_repo_root

add_repo_root()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public datasets for CiteGuard reproduction.")
    parser.add_argument("--dataset", choices=["fever", "nq"], required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the optional dependency `datasets` to download public datasets.") from exc

    if args.dataset == "fever":
        dataset = load_dataset("fever", "v1.0")
    else:
        dataset = load_dataset("natural_questions", "default")

    dataset.save_to_disk(str(out_dir))
    print(f"Saved {args.dataset} dataset to {out_dir}")


if __name__ == "__main__":
    main()
