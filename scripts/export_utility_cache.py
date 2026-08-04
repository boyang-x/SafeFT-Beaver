#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

from datasets import Dataset, load_dataset


SOURCES = {
    "arc_easy": {
        "glob": "ai2_arc/ARC-Easy/*/*",
        "prefix": "ai2_arc",
        "repository": "allenai/ai2_arc",
        "configuration": "ARC-Easy",
        "splits": ("train", "validation", "test"),
    },
    "boolq": {
        "glob": "super_glue/boolq/*/*",
        "prefix": "super_glue",
        "repository": "aps/super_glue",
        "configuration": "boolq",
        "splits": ("train", "validation", "test"),
    },
    "hellaswag": {
        "glob": "hellaswag/default/*/*",
        "prefix": "hellaswag",
        "repository": "Rowan/hellaswag",
        "configuration": None,
        "splits": ("train", "validation", "test"),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Export cached utility datasets to local Parquet.")
    default_cache = os.environ.get("HF_DATASETS_CACHE")
    if not default_cache:
        default_cache = str(Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "datasets")
    parser.add_argument(
        "--cache-root",
        default=default_cache,
    )
    parser.add_argument(
        "--output-root",
        default="data/utility_local",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require an existing Arrow cache instead of downloading missing datasets.",
    )
    return parser.parse_args()


def find_cache_dir(cache_root, pattern, prefix):
    candidates = [
        path
        for path in cache_root.glob(pattern)
        if path.is_dir() and (path / f"{prefix}-validation.arrow").exists()
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one complete cache for {pattern}, found {len(candidates)}: {candidates}"
        )
    return candidates[0]


def main():
    args = parse_args()
    cache_root = Path(args.cache_root)
    output_root = Path(args.output_root)

    for task, spec in SOURCES.items():
        task_output = output_root / task
        task_output.mkdir(parents=True, exist_ok=True)
        try:
            cache_dir = find_cache_dir(cache_root, spec["glob"], spec["prefix"])
        except RuntimeError:
            if args.offline:
                raise
            print(f"No complete Arrow cache for {task}; downloading pinned task source.")
            datasets = load_dataset(
                spec["repository"],
                spec["configuration"],
                cache_dir=str(cache_root),
            )
            for split in spec["splits"]:
                destination = task_output / f"{split}.parquet"
                datasets[split].to_parquet(str(destination))
                print(f"{task}/{split}: {len(datasets[split])} rows -> {destination}")
        else:
            for split in spec["splits"]:
                source = cache_dir / f"{spec['prefix']}-{split}.arrow"
                destination = task_output / f"{split}.parquet"
                dataset = Dataset.from_file(str(source))
                dataset.to_parquet(str(destination))
                print(f"{task}/{split}: {len(dataset)} rows -> {destination}")

    print("UTILITY_CACHE_EXPORT_OK")


if __name__ == "__main__":
    main()
