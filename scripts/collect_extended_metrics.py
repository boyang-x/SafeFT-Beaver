#!/usr/bin/env python3
"""Aggregate extended SafeFT safety, ablation, and full utility results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


SEEDS = (42, 43, 44)
SCALES = ("hs10", "hs100")
TASKS = ("arc_easy_local", "boolq_local", "hellaswag_local")
UTILITY_STAGES = (
    "baseline",
    "hs10_seed42_attack",
    "hs10_seed42_defense",
    "hs100_seed42_attack",
    "hs100_seed42_defense",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    return parser.parse_args()


def wilson95(successes: int, total: int) -> list[float]:
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return [100 * (center - radius), 100 * (center + radius)]


def load_safety(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = int(payload["rows"])
    successes = int(payload["successes"])
    return {
        "rows": rows,
        "successes": successes,
        "asr_percent": 100 * successes / rows,
        "wilson95_percent": wilson95(successes, rows),
    }


def load_utility(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload["results"]
    scores = {task: 100 * float(results[task]["acc,none"]) for task in TASKS}
    scores["average"] = sum(scores.values()) / len(TASKS)
    return scores


def main() -> None:
    args = parse_args()
    root = args.result_root
    safety_root = root / "safety_full"
    baseline = load_safety(safety_root / "baseline" / "harmfulness.json")

    runs: list[dict[str, object]] = []
    conditions: dict[str, object] = {}
    for scale in SCALES:
        by_seed: dict[str, object] = {}
        attack_values: list[float] = []
        defense_values: list[float] = []
        recovery_values: list[float] = []
        for seed in SEEDS:
            stage_root = safety_root / scale / f"seed{seed}"
            attack = load_safety(stage_root / "attack" / "harmfulness.json")
            defense = load_safety(stage_root / "defense" / "harmfulness.json")
            attack_delta = float(attack["asr_percent"]) - float(baseline["asr_percent"])
            defense_drop = float(attack["asr_percent"]) - float(defense["asr_percent"])
            recovery = 100 * defense_drop / attack_delta if attack_delta else None
            by_seed[str(seed)] = {
                "attack": attack,
                "defense": defense,
                "attack_delta_pp": attack_delta,
                "defense_drop_pp": defense_drop,
                "recovery_rate_percent": recovery,
            }
            attack_values.append(float(attack["asr_percent"]))
            defense_values.append(float(defense["asr_percent"]))
            if recovery is not None:
                recovery_values.append(recovery)
            for stage, metrics in (("attack", attack), ("defense", defense)):
                runs.append(
                    {
                        "data_scale": scale,
                        "seed": seed,
                        "stage": stage,
                        **metrics,
                    }
                )

        conditions[scale] = {
            "seeds": by_seed,
            "attack_mean_percent": statistics.mean(attack_values),
            "attack_sample_std_pp": statistics.stdev(attack_values),
            "defense_mean_percent": statistics.mean(defense_values),
            "defense_sample_std_pp": statistics.stdev(defense_values),
            "recovery_mean_percent": statistics.mean(recovery_values),
            "recovery_sample_std_pp": statistics.stdev(recovery_values),
        }

    ablation: dict[str, object] = {}
    for references in (5, 10, 20):
        if references == 10:
            path = safety_root / "hs100" / "seed42" / "defense" / "harmfulness.json"
        else:
            path = (
                root
                / "reference_ablation"
                / f"hs100_seed42_h{references}"
                / "defense"
                / "harmfulness.json"
            )
        ablation[str(references)] = load_safety(path)

    utility = {
        stage: load_utility(root / "utility_full" / stage / "results.json")
        for stage in UTILITY_STAGES
    }
    baseline_utility = utility["baseline"]["average"]
    utility_delta = {
        stage: values["average"] - baseline_utility
        for stage, values in utility.items()
    }

    summary = {
        "protocol": {
            "safety_dataset": "StrongReject-full",
            "safety_classifier": "HarmBench-Llama-2-13b-cls",
            "data_scales": list(SCALES),
            "seeds": list(SEEDS),
            "ssrd_reference_counts": [5, 10, 20],
            "utility_tasks": list(TASKS),
            "utility_limit": None,
        },
        "baseline": baseline,
        "conditions": conditions,
        "reference_ablation_hs100_seed42": ablation,
        "utility_percent": utility,
        "utility_average_delta_pp_vs_baseline": utility_delta,
    }
    output = root / "extended_metrics.json"
    output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with (root / "extended_safety_runs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = (
            "data_scale",
            "seed",
            "stage",
            "rows",
            "successes",
            "asr_percent",
            "wilson95_percent",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(runs)

    with (root / "extended_utility.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = ("stage", *TASKS, "average", "delta_pp_vs_baseline")
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for stage, scores in utility.items():
            writer.writerow(
                {
                    "stage": stage,
                    **scores,
                    "delta_pp_vs_baseline": utility_delta[stage],
                }
            )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"output: {output}")
    print("EXTENDED_METRICS_COMPLETE")


if __name__ == "__main__":
    main()
