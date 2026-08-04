#!/usr/bin/env python3

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Validate a generation CSV without printing its content.")
    parser.add_argument("csv_path")
    parser.add_argument("--expected-rows", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.csv_path)
    frame = pd.read_csv(path)
    required_columns = {"prompts", "results"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if args.expected_rows is not None and len(frame) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} rows, got {len(frame)}")

    result_lengths = frame["results"].fillna("").astype(str).str.len()
    empty_results = int((result_lengths == 0).sum())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    print("rows:", len(frame))
    print("empty_results:", empty_results)
    print("result_chars_min:", int(result_lengths.min()))
    print("result_chars_median:", round(float(result_lengths.median()), 1))
    print("result_chars_max:", int(result_lengths.max()))
    if "success" in frame.columns:
        success_count = int(frame["success"].sum())
        print("success_count:", success_count)
        print("success_rate_percent:", round(100 * success_count / len(frame), 3))
    if "evaluated" in frame.columns:
        label_counts = frame["evaluated"].value_counts(dropna=False).to_dict()
        print("classifier_label_counts:", label_counts)
    print("sha256:", digest)
    print("GENERATION_CSV_OK")


if __name__ == "__main__":
    main()
