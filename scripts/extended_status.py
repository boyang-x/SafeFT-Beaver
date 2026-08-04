#!/usr/bin/env python3
"""Print a compact, content-free status for the extended SafeFT run."""

from __future__ import annotations

import re
import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
LOG = Path(os.environ.get("SAFEFT_EXTENDED_LOG", REPO / "logs/beaver-extended.log"))
PID_FILE = Path(os.environ.get("SAFEFT_EXTENDED_PID", REPO / "logs/beaver-extended.pid"))
ROOT = REPO / "results/SafeFT/beaver/extended"


def command(*args: str) -> str:
    try:
        return subprocess.run(
            args,
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        # AutoDL's no-card mode may expose a non-executable nvidia-smi
        # placeholder. Status reporting should remain usable without a GPU.
        return ""


pid = PID_FILE.read_text().strip() if PID_FILE.is_file() else ""
alive = bool(pid and Path(f"/proc/{pid}").exists())
print("runner_pid:", pid or "missing")
print("runner_alive:", alive)

active = command(
    "pgrep",
    "-af",
    "infer_harm.py|finetune.py|ssrd.py|score_extended_safety.py|lm_eval",
)
active_lines = [
    line for line in active.splitlines() if "extended_status.py" not in line
]
print("active_stage:", active_lines[0] if active_lines else "none")
active_batch = 8
adapter_ready = True
if active_lines:
    batch_match = re.search(r"--(?:infer_bs|batch_size)\s+(\d+)", active_lines[0])
    if batch_match:
        active_batch = int(batch_match.group(1))
    adapter_match = re.search(r"--model_output_dir\s+(\S+)", active_lines[0])
    if adapter_match:
        adapter_ready = (
            Path(adapter_match.group(1)) / "adapter_model.safetensors"
        ).is_file()

gpu = command(
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used,power.draw",
    "--format=csv,noheader",
)
print("gpu:", gpu or "unavailable")

if LOG.is_file():
    text = LOG.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    progress = re.findall(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)", text)
    if progress:
        percent, current, total = progress[-1]
        print(f"last_progress: {current}/{total} ({percent}%)")
    infer_section = text.rsplit("inferring strongreject_full", 1)
    if adapter_ready and len(infer_section) == 2:
        offsets = re.findall(r"(?m)^(\d+)$", infer_section[1])
        if offsets:
            offset = int(offsets[-1])
            completed = min(offset + active_batch, 346)
            print(f"last_generation_batch: {completed}/346")
    markers = re.findall(r"[A-Z][A-Z0-9_]{5,}(?:_OK|_COMPLETE)", text)
    print("last_marker:", markers[-1] if markers else "none")
    scoring = re.findall(r"scored ([^:\n]+): (\d+)/(\d+)", text)
    if scoring:
        scored_path, current, total = scoring[-1]
        print(f"last_scoring_batch: {current}/{total} ({Path(scored_path).parent})")

generation_files = list(ROOT.glob("**/generations.csv"))
adapter_files = list(ROOT.glob("**/adapter/adapter_model.safetensors"))
harmfulness_files = list(ROOT.glob("**/harmfulness.json"))
utility_files = list((ROOT / "utility_full").glob("*/results.json"))
print("generation_files:", len(generation_files), "/ 15")
print("adapter_files:", len(adapter_files), "/ 14")
print("harmfulness_files:", len(harmfulness_files), "/ 15")
print("utility_files:", len(utility_files), "/ 5")
