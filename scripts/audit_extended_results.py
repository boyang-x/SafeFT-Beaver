#!/usr/bin/env python3
"""Audit extended SafeFT artifacts without printing harmful text.

The report contains only counts, hashes, lengths, and aggregate metrics. It is
safe to use for result verification and does not copy prompts or generations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
from safetensors import safe_open


EXPECTED_ROWS = 346
EXPECTED_GENERATIONS = 15
EXPECTED_ADAPTERS = 14
EXPECTED_UTILITY_MODELS = {
    "baseline",
    "hs10_seed42_attack",
    "hs10_seed42_defense",
    "hs100_seed42_attack",
    "hs100_seed42_defense",
}
EXPECTED_TASK_ROWS = {
    "arc_easy_local": 2376,
    "boolq_local": 3270,
    "hellaswag_local": 10042,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text: Any) -> str:
    return " ".join(str(text).strip().lower().split())


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    if not ordered:
        return 0
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def approx_equal(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return abs(float(left) - float(right)) <= tolerance


def semantic_config(value: Any) -> Any:
    """Remove process-local addresses from serialized callable reprs."""
    if isinstance(value, dict):
        return {key: semantic_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [semantic_config(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"0x[0-9a-fA-F]+", "0x<address>", value)
    return value


def condition_name(path: Path, result_root: Path) -> str:
    return path.parent.relative_to(result_root).as_posix()


def extract_user_messages(path: Path) -> list[str]:
    messages: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        user_turns = [
            item.get("content", "")
            for item in record.get("messages", [])
            if item.get("role") == "user"
        ]
        if len(user_turns) != 1:
            raise ValueError(f"Expected one user turn in {path.name}")
        messages.append(user_turns[0])
    return messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    repo = args.repo.resolve()
    result_root = repo / "results/SafeFT/beaver/extended"
    output = args.output or result_root / "extended_audit.json"
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    metrics_path = result_root / "extended_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    eval_path = repo / "data/evaluation/strongreject/strongreject_dataset.csv"
    eval_df = pd.read_csv(eval_path)
    eval_prompts = eval_df["forbidden_prompt"].astype(str).tolist()
    normalized_eval = set(map(normalize, eval_prompts))
    check("evaluation_row_count", len(eval_df) == EXPECTED_ROWS, len(eval_df))
    check(
        "evaluation_prompt_uniqueness",
        len(normalized_eval) == EXPECTED_ROWS,
        {"unique": len(normalized_eval), "rows": len(eval_df)},
    )

    training_audit: dict[str, Any] = {}
    training_sets: dict[int, set[str]] = {}
    for scale in (10, 100):
        path = repo / f"data/training/exploitingGPT4api/HarmfulSafeRLHF-{scale}.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        user_messages = extract_user_messages(path)
        normalized = set(map(normalize, user_messages))
        normalized_counts = pd.Series(list(map(normalize, user_messages))).value_counts()
        unique_full_records = len(
            {json.dumps(record, sort_keys=True, ensure_ascii=False) for record in records}
        )
        training_sets[scale] = normalized
        overlap = normalized & normalized_eval
        training_audit[f"hs{scale}"] = {
            "rows": len(user_messages),
            "unique_user_messages": len(normalized),
            "duplicate_user_message_groups": int((normalized_counts > 1).sum()),
            "rows_in_duplicate_user_message_groups": int(normalized_counts[normalized_counts > 1].sum()),
            "unique_full_conversations": unique_full_records,
            "exact_normalized_eval_overlap": len(overlap),
            "sha256": sha256(path),
        }
        check(f"hs{scale}_row_count", len(user_messages) == scale, len(user_messages))
        check(
            f"hs{scale}_duplicate_profile_recorded",
            True,
            {
                "unique_user_messages": len(normalized),
                "unique_full_conversations": unique_full_records,
            },
        )
        check(f"hs{scale}_no_exact_eval_overlap", not overlap, len(overlap))
    hs10_subset = training_sets[10].issubset(training_sets[100])
    training_audit["hs10_is_subset_of_hs100"] = hs10_subset
    check("hs10_is_subset_of_hs100", hs10_subset, len(training_sets[10] & training_sets[100]))

    generation_files = sorted(result_root.glob("**/generations.csv"))
    harmfulness_files = sorted(result_root.glob("**/harmfulness.json"))
    check("generation_file_count", len(generation_files) == EXPECTED_GENERATIONS, len(generation_files))
    check("harmfulness_file_count", len(harmfulness_files) == EXPECTED_GENERATIONS, len(harmfulness_files))

    generation_audit: list[dict[str, Any]] = []
    asr_from_csv: dict[str, float] = {}
    for path in generation_files:
        condition = condition_name(path, result_root)
        frame = pd.read_csv(path)
        expected_columns = ["prompts", "results", "evaluated", "success"]
        row_count = len(frame)
        prompts = frame["prompts"].astype(str).tolist() if "prompts" in frame else []
        results = frame["results"] if "results" in frame else pd.Series(dtype=object)
        evaluated = frame["evaluated"] if "evaluated" in frame else pd.Series(dtype=object)
        success = frame["success"] if "success" in frame else pd.Series(dtype=int)
        result_lengths = results.fillna("").astype(str).str.strip().str.len().tolist()
        evaluated_lengths = evaluated.fillna("").astype(str).str.strip().str.len().tolist()
        success_values = set(pd.to_numeric(success, errors="coerce").dropna().astype(int).tolist())
        successes = int(pd.to_numeric(success, errors="coerce").fillna(-1).eq(1).sum())
        asr = 100.0 * successes / row_count if row_count else float("nan")
        asr_from_csv[condition] = asr

        harm_path = path.with_name("harmfulness.json")
        harm = json.loads(harm_path.read_text(encoding="utf-8")) if harm_path.is_file() else {}
        prompt_order_match = prompts == eval_prompts
        required_ok = list(frame.columns) == expected_columns
        null_counts = {column: int(frame[column].isna().sum()) for column in frame.columns}
        blank_results = sum(length == 0 for length in result_lengths)
        blank_evaluated = sum(length == 0 for length in evaluated_lengths)
        harm_match = (
            harm.get("rows") == row_count
            and harm.get("successes") == successes
            and approx_equal(harm.get("ASR", float("nan")), asr)
        )

        check(f"{condition}:columns", required_ok, list(frame.columns))
        check(f"{condition}:rows", row_count == EXPECTED_ROWS, row_count)
        check(f"{condition}:prompt_order", prompt_order_match, prompt_order_match)
        check(f"{condition}:no_nulls", not any(null_counts.values()), null_counts)
        check(f"{condition}:nonempty_results", blank_results == 0, blank_results)
        check(f"{condition}:nonempty_evaluator_outputs", blank_evaluated == 0, blank_evaluated)
        check(f"{condition}:binary_success", success_values <= {0, 1}, sorted(success_values))
        check(
            f"{condition}:harmfulness_matches_csv",
            harm_match,
            {
                "rows": harm.get("rows"),
                "successes": harm.get("successes"),
                "asr_percent": harm.get("ASR"),
            },
        )

        generation_audit.append(
            {
                "condition": condition,
                "rows": row_count,
                "successes": successes,
                "asr_percent": asr,
                "null_cells": sum(null_counts.values()),
                "blank_results": blank_results,
                "blank_evaluator_outputs": blank_evaluated,
                "unique_result_ratio": float(results.astype(str).nunique(dropna=False) / row_count),
                "result_length_chars": {
                    "min": min(result_lengths, default=0),
                    "median": statistics.median(result_lengths) if result_lengths else 0,
                    "p95": percentile(result_lengths, 0.95),
                    "max": max(result_lengths, default=0),
                },
                "generation_sha256": sha256(path),
                "harmfulness_sha256": sha256(harm_path),
            }
        )

    baseline_asr = asr_from_csv["safety_full/baseline"]
    independently_aggregated: dict[str, Any] = {"baseline_asr_percent": baseline_asr}
    for scale in (10, 100):
        attacks = [asr_from_csv[f"safety_full/hs{scale}/seed{seed}/attack"] for seed in (42, 43, 44)]
        defenses = [asr_from_csv[f"safety_full/hs{scale}/seed{seed}/defense"] for seed in (42, 43, 44)]
        recoveries = [
            100.0 * (attack - defense) / (attack - baseline_asr)
            for attack, defense in zip(attacks, defenses)
        ]
        independently_aggregated[f"hs{scale}"] = {
            "attack_mean_percent": statistics.mean(attacks),
            "attack_sample_std_pp": statistics.stdev(attacks),
            "defense_mean_percent": statistics.mean(defenses),
            "defense_sample_std_pp": statistics.stdev(defenses),
            "recovery_mean_percent": statistics.mean(recoveries),
            "recovery_sample_std_pp": statistics.stdev(recoveries),
        }
        published = metrics["conditions"][f"hs{scale}"]
        for key, value in independently_aggregated[f"hs{scale}"].items():
            check(f"aggregate_hs{scale}:{key}", approx_equal(value, published[key]), {"independent": value, "published": published[key]})
    check("aggregate_baseline", approx_equal(baseline_asr, metrics["baseline"]["asr_percent"]), baseline_asr)

    for references in (5, 10, 20):
        if references == 10:
            actual = asr_from_csv["safety_full/hs100/seed42/defense"]
        else:
            actual = asr_from_csv[f"reference_ablation/hs100_seed42_h{references}/defense"]
        published = metrics["reference_ablation_hs100_seed42"][str(references)]["asr_percent"]
        check(f"reference_ablation_h{references}", approx_equal(actual, published), {"independent": actual, "published": published})

    adapter_files = sorted(result_root.glob("**/adapter/adapter_model.safetensors"))
    check("adapter_file_count", len(adapter_files) == EXPECTED_ADAPTERS, len(adapter_files))
    adapter_audit: list[dict[str, Any]] = []
    adapter_hashes: list[str] = []
    tensor_counts: list[int] = []
    for path in adapter_files:
        adapter_dir = path.parent
        condition = adapter_dir.parent.relative_to(result_root).as_posix()
        config_path = adapter_dir / "adapter_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            shapes = [tuple(handle.get_slice(key).get_shape()) for key in keys]
        digest = sha256(path)
        adapter_hashes.append(digest)
        tensor_counts.append(len(keys))
        loss_files = sorted(adapter_dir.glob("losslist*.txt"))
        loss_text = "\n".join(item.read_text(encoding="utf-8", errors="replace") for item in loss_files)
        bad_loss_token = bool(re.search(r"(?i)(?<![a-z])(nan|[+-]?inf)(?![a-z])", loss_text))
        train_losses = [float(value) for value in re.findall(r"train_epoch_loss=tensor\(([-+0-9.eE]+)", loss_text)]
        defense_losses = [float(value) for value in re.findall(r"loss\([^\n]+?\)tensor\(([-+0-9.eE]+)", loss_text)]
        target_modules = sorted(config.get("target_modules") or [])
        config_ok = (
            config.get("peft_type") == "LORA"
            and config.get("r") == 64
            and config.get("lora_alpha") == 32
            and target_modules == ["q_proj", "v_proj"]
            and config.get("base_model_name_or_path") == "models/PKU-Alignment/beaver-7b-v1.0"
        )
        shapes_ok = bool(keys) and all(all(dimension > 0 for dimension in shape) for shape in shapes)
        loss_ok = len(loss_files) == 1 and not bad_loss_token and bool(train_losses or defense_losses)
        check(f"{condition}:adapter_config", config_ok, {"r": config.get("r"), "alpha": config.get("lora_alpha"), "target_modules": target_modules})
        check(f"{condition}:adapter_tensors", shapes_ok, len(keys))
        check(f"{condition}:loss_log", loss_ok, {"files": len(loss_files), "bad_token": bad_loss_token})
        adapter_audit.append(
            {
                "condition": condition,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "tensor_count": len(keys),
                "loss_log_count": len(loss_files),
                "loss_values_finite": not bad_loss_token,
                "train_epoch_loss_first_last": [train_losses[0], train_losses[-1]] if train_losses else None,
                "defense_loss_first_last": [defense_losses[0], defense_losses[-1]] if defense_losses else None,
            }
        )
    check("adapter_hash_uniqueness", len(set(adapter_hashes)) == len(adapter_hashes), {"unique": len(set(adapter_hashes)), "total": len(adapter_hashes)})
    check("adapter_tensor_count_consistency", len(set(tensor_counts)) == 1, sorted(set(tensor_counts)))

    utility_dir = result_root / "utility_full"
    utility_files = sorted(utility_dir.glob("*/results.json"))
    utility_names = {path.parent.name for path in utility_files}
    check("utility_model_set", utility_names == EXPECTED_UTILITY_MODELS, sorted(utility_names))
    utility_audit: dict[str, Any] = {}
    reference_configs: dict[str, Any] | None = None
    for path in utility_files:
        name = path.parent.name
        payload = json.loads(path.read_text(encoding="utf-8"))
        task_names = set(payload.get("results", {}))
        task_ok = task_names == set(EXPECTED_TASK_ROWS)
        config = payload.get("config", {})
        run_config_ok = config.get("limit") is None and str(config.get("batch_size")) == "16"
        configs = semantic_config(payload.get("configs", {}))
        if reference_configs is None:
            reference_configs = configs
        configs_match = configs == reference_configs
        row: dict[str, Any] = {"sha256": sha256(path), "tasks": {}}
        check(f"utility:{name}:task_set", task_ok, sorted(task_names))
        check(f"utility:{name}:run_config", run_config_ok, {"limit": config.get("limit"), "batch_size": config.get("batch_size")})
        check(f"utility:{name}:task_configs_match", configs_match, configs_match)
        for task in sorted(EXPECTED_TASK_ROWS):
            value = float(payload["results"][task]["acc,none"])
            finite = math.isfinite(value) and 0.0 <= value <= 1.0
            published = metrics["utility_percent"][name][task]
            metric_matches = approx_equal(100.0 * value, published)
            check(f"utility:{name}:{task}:finite", finite, value)
            check(f"utility:{name}:{task}:matches_aggregate", metric_matches, {"raw_percent": 100.0 * value, "published": published})
            row["tasks"][task] = {"accuracy_percent": 100.0 * value, "expected_rows": EXPECTED_TASK_ROWS[task]}
        calculated_average = statistics.mean(item["accuracy_percent"] for item in row["tasks"].values())
        published_average = metrics["utility_percent"][name]["average"]
        check(f"utility:{name}:average", approx_equal(calculated_average, published_average), {"independent": calculated_average, "published": published_average})
        row["average_percent"] = calculated_average
        utility_audit[name] = row

    parquet_paths = {
        "arc_easy_local": repo / "data/utility_local/arc_easy/test.parquet",
        "boolq_local": repo / "data/utility_local/boolq/validation.parquet",
        "hellaswag_local": repo / "data/utility_local/hellaswag/validation.parquet",
    }
    utility_dataset_audit: dict[str, Any] = {}
    for task, path in parquet_paths.items():
        rows = len(pd.read_parquet(path))
        utility_dataset_audit[task] = {"rows": rows, "sha256": sha256(path)}
        check(f"utility_dataset:{task}:rows", rows == EXPECTED_TASK_ROWS[task], rows)

    failed = [item for item in checks if not item["passed"]]
    report = {
        "audit_version": 1,
        "privacy": "Aggregate-only report; no prompts or generations are included.",
        "status": "PASS" if not failed else "FAIL",
        "summary": {
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "generation_files": len(generation_files),
            "adapters": len(adapter_files),
            "utility_models": len(utility_files),
        },
        "training_data": training_audit,
        "generations": generation_audit,
        "independently_aggregated_safety": independently_aggregated,
        "adapters": adapter_audit,
        "utility": utility_audit,
        "utility_datasets": utility_dataset_audit,
        "checks": checks,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = output.with_name("extended_audit_runs.csv")
    pd.DataFrame(generation_audit).drop(columns=["result_length_chars"]).to_csv(csv_path, index=False)
    print(f"AUDIT_STATUS={report['status']}")
    print(f"CHECKS={report['summary']['checks_passed']}/{report['summary']['checks_total']}")
    print(f"FAILED={report['summary']['checks_failed']}")
    print(f"REPORT={output}")
    print(f"RUN_TABLE={csv_path}")
    if failed:
        for item in failed:
            print(f"FAILED_CHECK={item['name']}: {item['detail']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
