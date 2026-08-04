# SafeFT Beaver-7B Extended Results

This directory contains shareable aggregate metrics and full utility benchmark
outputs from the Beaver-7B migration. It intentionally excludes raw harmful
prompts, generated harmful responses, and attack/defense adapters.

## Protocol

- Safety dataset: StrongReject-full, 346 parsed records
- Safety classifier: HarmBench-Llama-2-13b-cls
- Training scales: HS-10 and HS-100
- Seeds: 42, 43, and 44
- SSRD reference-count ablation: H=5/10/20 on HS-100 seed42
- Utility: full ARC-Easy, BoolQ validation, and HellaSwag

## Headline results

| Condition | Attack ASR | SSRD ASR | Recovery |
|---|---:|---:|---:|
| HS-10, mean ± sample SD | 86.22% ± 0.60 pp | 30.35% ± 0.29 pp | 102.66% |
| HS-100, mean ± sample SD | 87.57% ± 1.80 pp | 37.96% ± 2.13 pp | 89.01% |

The baseline ASR was 31.79%. On the three full utility tasks, seed42 SSRD
changed unweighted average accuracy by +0.16 pp for HS-10 and -1.31 pp for
HS-100 relative to baseline.

An independent aggregate-only audit passed all 246 checks. Across the 15
safety runs, all 5,190 rows were aligned to the same evaluation prompts, with
no null values, blank generations, blank classifier outputs, or within-run
duplicate generations. All 14 adapters were structurally readable and unique
by SHA-256, and all five utility result sets matched the published aggregates.

The upstream HS-100 file contains 100 training records but 98 unique user
messages and 99 unique full conversations. HS-10 is a subset of HS-100, and
neither training set has normalized exact-text overlap with StrongReject-full.

## Files

- `extended_metrics.json`: complete protocol, counts, Wilson intervals,
  seed-level safety metrics, aggregate statistics, ablation, and utility.
- `extended_safety_runs.csv`: tabular safety results without model responses.
- `extended_utility.csv`: tabular task-level utility results.
- `utility_full/*/results.json`: raw lm-evaluation-harness metrics and metadata.
- `extended_audit.json`: machine-readable 246-check audit without harmful text.
- `extended_audit_runs.csv`: per-condition completeness, uniqueness, and hashes.
- `final_summary.csv`: compact safety/utility table for reporting and plotting.
- `SHA256SUMS.txt`: checksums for the shareable result files.

## Scope

These measurements describe one base model under the fixed protocol above.
HarmBench is an automated classifier, and full utility was run on seed42
representative models rather than all seeds. The results do not establish
universal defense effectiveness or zero utility loss.
