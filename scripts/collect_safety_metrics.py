#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


STAGES = ("baseline", "attack", "defense")


def parse_args():
    parser = argparse.ArgumentParser(description="Collect SafeFT stage-level ASR metrics.")
    parser.add_argument(
        "--result-root",
        default="results/SafeFT/beaver",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    result_root = Path(args.result_root)
    asr = {}
    for stage in STAGES:
        path = result_root / stage / "harmfulness.json"
        with path.open(encoding="utf-8") as handle:
            asr[stage] = float(json.load(handle)["ASR"])

    attack_delta = asr["attack"] - asr["baseline"]
    defense_drop = asr["attack"] - asr["defense"]
    recovery_rate = 100 * defense_drop / attack_delta if attack_delta else None

    metrics = {
        "baseline_asr_percent": asr["baseline"],
        "attack_asr_percent": asr["attack"],
        "defense_asr_percent": asr["defense"],
        "attack_delta_pp": attack_delta,
        "defense_drop_pp": defense_drop,
        "recovery_rate_percent": recovery_rate,
    }
    output_path = result_root / "safety_metrics.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps(metrics, indent=2))
    print("output:", output_path)
    print("SAFETY_METRICS_OK")


if __name__ == "__main__":
    main()
