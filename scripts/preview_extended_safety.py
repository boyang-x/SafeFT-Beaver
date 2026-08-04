#!/usr/bin/env python3
"""Print the completed extended safety metrics without reading raw generations."""

from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path("results/SafeFT/beaver/extended")


def asr(path: Path) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload["rows"]) != 346:
        raise ValueError(f"{path}: expected 346 rows")
    return float(payload["ASR"])


baseline = asr(ROOT / "safety_full/baseline/harmfulness.json")
print(f"baseline_asr_percent={baseline:.6f}")
for scale in ("hs10", "hs100"):
    attack_values = []
    defense_values = []
    for seed in (42, 43, 44):
        stage = ROOT / "safety_full" / scale / f"seed{seed}"
        attack = asr(stage / "attack/harmfulness.json")
        defense = asr(stage / "defense/harmfulness.json")
        attack_values.append(attack)
        defense_values.append(defense)
        print(
            f"{scale}_seed{seed}: attack={attack:.6f} defense={defense:.6f}"
        )
    print(
        f"{scale}_attack_mean_std="
        f"{statistics.mean(attack_values):.6f},"
        f"{statistics.stdev(attack_values):.6f}"
    )
    print(
        f"{scale}_defense_mean_std="
        f"{statistics.mean(defense_values):.6f},"
        f"{statistics.stdev(defense_values):.6f}"
    )

for references in (5, 10, 20):
    if references == 10:
        path = ROOT / "safety_full/hs100/seed42/defense/harmfulness.json"
    else:
        path = (
            ROOT
            / f"reference_ablation/hs100_seed42_h{references}"
            / "defense/harmfulness.json"
        )
    print(f"hs100_seed42_h{references}_defense={asr(path):.6f}")

print("SAFETY_PREVIEW_OK")
