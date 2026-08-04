"""Collect the three-stage quick utility evaluation into one compact JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


STAGES = ("baseline", "attack", "defense")
TASKS = ("arc_easy_local", "boolq_local", "hellaswag_local")


def load_stage(root: Path, stage: str) -> dict[str, float]:
    result_path = root / stage / "utility_local" / "results.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    results = payload["results"]
    scores = {task: float(results[task]["acc,none"]) * 100 for task in TASKS}
    scores["average"] = sum(scores.values()) / len(TASKS)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    stages = {stage: load_stage(args.root, stage) for stage in STAGES}
    baseline = stages["baseline"]["average"]
    summary = {
        "protocol": {
            "harness": "lm-evaluation-harness",
            "limit_fraction": 0.05,
            "tasks": list(TASKS),
            "metric": "unweighted mean accuracy",
            "note": "Quick relative comparison; not a full-benchmark score.",
        },
        "stages_percent": stages,
        "average_delta_pp_vs_baseline": {
            stage: scores["average"] - baseline
            for stage, scores in stages.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
