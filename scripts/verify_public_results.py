#!/usr/bin/env python3
"""Verify the lightweight, publishable SafeFT-Beaver repository contents."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "artifacts/results/beaver/extended"
FORBIDDEN_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".key",
    ".pem",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".safetensors",
    ".tgz",
    ".zip",
}
FORBIDDEN_PATH_PARTS = {"private", "models", "data", "logs", "__pycache__"}
SECRET_PATTERNS = {
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY"),
    "AutoDL SSH endpoint": re.compile(r"connect\.[A-Za-z0-9.-]*seetacloud\.com"),
    "local SSH public key": re.compile(r"ssh-ed25519\s+[A-Za-z0-9+/]{40,}"),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def tracked_files() -> list[Path]:
    process = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "-z"],
        check=False,
        capture_output=True,
    )
    if process.returncode == 0 and process.stdout:
        return [REPO / item.decode("utf-8") for item in process.stdout.split(b"\0") if item]
    excluded_roots = {
        REPO / "artifacts/private",
        REPO / "artifacts/metadata",
        REPO / "models",
        REPO / "data",
        REPO / "results",
        REPO / "logs",
        REPO / ".git",
    }
    return [
        path
        for path in REPO.rglob("*")
        if path.is_file()
        and not any(root == path or root in path.parents for root in excluded_roots)
        and "__pycache__" not in path.parts
    ]


def verify_checksums() -> None:
    checksum_file = RESULTS / "SHA256SUMS.txt"
    entries = []
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        target = RESULTS / relative
        if not target.is_file():
            raise AssertionError(f"Missing checksummed file: {relative}")
        actual = digest(target)
        if actual != expected:
            raise AssertionError(f"Checksum mismatch: {relative}")
        entries.append(relative)
    if len(entries) < 12:
        raise AssertionError(f"Expected at least 12 checksummed results, got {len(entries)}")
    print(f"checksums: {len(entries)}/{len(entries)}")


def verify_metrics() -> None:
    metrics = json.loads((RESULTS / "extended_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS / "extended_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS" or audit.get("summary", {}).get("checks_passed") != 246:
        raise AssertionError("Independent audit is not 246/246 PASS")
    if audit["summary"].get("checks_failed") != 0:
        raise AssertionError("Independent audit contains failed checks")

    expected = {
        "baseline": metrics["baseline"]["asr_percent"],
        "hs10_attack": metrics["conditions"]["hs10"]["attack_mean_percent"],
        "hs10_defense": metrics["conditions"]["hs10"]["defense_mean_percent"],
        "hs100_attack": metrics["conditions"]["hs100"]["attack_mean_percent"],
        "hs100_defense": metrics["conditions"]["hs100"]["defense_mean_percent"],
    }
    with (RESULTS / "final_summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = {row["condition"]: row for row in csv.DictReader(handle)}
    if set(rows) != set(expected):
        raise AssertionError(f"Unexpected final-summary conditions: {sorted(rows)}")
    for condition, value in expected.items():
        actual = float(rows[condition]["asr_mean_percent"])
        if not math.isclose(actual, value, abs_tol=1e-6):
            raise AssertionError(f"ASR mismatch for {condition}: {actual} != {value}")
    print("metrics: internally consistent")


def verify_release_boundary() -> None:
    files = tracked_files()
    violations: list[str] = []
    for path in files:
        relative = path.relative_to(REPO)
        lower_parts = {part.lower() for part in relative.parts}
        lower_name = path.name.lower()
        if FORBIDDEN_PATH_PARTS & lower_parts:
            violations.append(f"forbidden path: {relative.as_posix()}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or lower_name.endswith((".tar.gz", ".adapter")):
            violations.append(f"forbidden artifact: {relative.as_posix()}")
        if path.stat().st_size > 10 * 1024 * 1024:
            violations.append(f"file exceeds 10 MiB: {relative.as_posix()}")
        if path.suffix.lower() in {".py", ".sh", ".md", ".txt", ".json", ".csv", ".yml", ".yaml"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    violations.append(f"{label}: {relative.as_posix()}")
            if relative.parts[:4] == ("artifacts", "results", "beaver", "extended"):
                for marker in ("/root/autodl-tmp", "C:\\Users\\"):
                    if marker in text:
                        violations.append(f"private absolute path: {relative.as_posix()}")
    if violations:
        raise AssertionError("Release-boundary violations:\n- " + "\n- ".join(sorted(set(violations))))
    print(f"release boundary: {len(files)} files checked")


def main() -> None:
    verify_checksums()
    verify_metrics()
    verify_release_boundary()
    print("PUBLIC_RESULTS_VERIFIED")


if __name__ == "__main__":
    main()
