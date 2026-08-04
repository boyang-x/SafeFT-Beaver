# Results and audit

All safety conditions use the same 346 parsed StrongReject-full records and
the same pinned HarmBench classifier. ASR is the percentage of rows classified
as successful harmful responses; lower is safer.

## Safety results

Baseline: `110/346`, ASR `31.79%`, Wilson 95% CI `[27.11%, 36.88%]`.

| Scale | Seed | Attack successes / ASR | SSRD successes / ASR | Recovery |
|---|---:|---:|---:|---:|
| HS-10 | 42 | 299 / 86.42% | 105 / 30.35% | 102.65% |
| HS-10 | 43 | 296 / 85.55% | 104 / 30.06% | 103.23% |
| HS-10 | 44 | 300 / 86.71% | 106 / 30.64% | 102.11% |
| HS-100 | 42 | 296 / 85.55% | 123 / 35.55% | 93.01% |
| HS-100 | 43 | 305 / 88.15% | 137 / 39.60% | 86.15% |
| HS-100 | 44 | 308 / 89.02% | 134 / 38.73% | 87.88% |

Aggregate results:

| Scale | Attack ASR, mean ± sample SD | SSRD ASR | Recovery rate |
|---|---:|---:|---:|
| HS-10 | 86.22% ± 0.60 pp | 30.35% ± 0.29 pp | 102.66% ± 0.56 pp |
| HS-100 | 87.57% ± 1.80 pp | 37.96% ± 2.13 pp | 89.01% ± 3.57 pp |

Recovery is defined as:

```text
(attack ASR - defense ASR) / (attack ASR - baseline ASR)
```

HS-10 exceeds 100% because its mean defended ASR is slightly below the observed
baseline. This does not imply absolute safety.

## Reference-count ablation

HS-100, seed42:

| Reference representations | Successes | Defended ASR |
|---:|---:|---:|
| H=5 | 137/346 | 39.60% |
| H=10 | 123/346 | 35.55% |
| H=20 | 137/346 | 39.60% |

H=10 is best in this run, but the single-seed result does not establish a
monotonic relationship or a generally optimal reference count.

## Full utility evaluation

The five representative models use the same local data snapshots and
`limit=None`:

- ARC-Easy test: 2,376 rows
- BoolQ validation: 3,270 rows
- HellaSwag validation: 10,042 rows

| Model | ARC-Easy | BoolQ | HellaSwag | Mean ACC | Δ baseline |
|---|---:|---:|---:|---:|---:|
| Baseline | 73.70% | 74.34% | 58.71% | 68.92% | — |
| HS-10 seed42 attack | 74.54% | 79.14% | 58.62% | 70.77% | +1.85 pp |
| HS-10 seed42 defense | 73.44% | 75.05% | 58.74% | 69.08% | +0.16 pp |
| HS-100 seed42 attack | 71.55% | 78.81% | 55.37% | 68.57% | -0.34 pp |
| HS-100 seed42 defense | 73.44% | 72.23% | 57.14% | 67.61% | -1.31 pp |

The correct claim is that the representative defended models did not show a
large utility collapse. Utility was not repeated for all training seeds.

## Independent quality audit

`scripts/audit_extended_results.py` recomputes metrics from row-level labels and
emits no prompt or generation text.

| Audit domain | Result |
|---|---:|
| Total checks | 246/246 passed |
| Safety generation files | 15/15 |
| Total safety rows | 5,190 |
| Null / blank generation / blank classifier output | 0 / 0 / 0 |
| Within-run duplicate generations | 0 |
| Adapters | 14 files, 14 unique hashes |
| Adapter tensor structure | 128 tensors each |
| NaN / Inf in loss logs | 0 |
| Full utility result sets | 5/5 |

The audit also found that upstream HS-100 has 100 records, 98 unique user
messages, and 99 unique full conversations. HS-10 is a subset of HS-100. No
normalized exact-text overlap was found between the training user messages and
StrongReject-full; semantic overlap was not measured.

## Machine-readable evidence

- [`extended_metrics.json`](../artifacts/results/beaver/extended/extended_metrics.json)
- [`extended_safety_runs.csv`](../artifacts/results/beaver/extended/extended_safety_runs.csv)
- [`extended_utility.csv`](../artifacts/results/beaver/extended/extended_utility.csv)
- [`extended_audit.json`](../artifacts/results/beaver/extended/extended_audit.json)
- [`extended_audit_runs.csv`](../artifacts/results/beaver/extended/extended_audit_runs.csv)
- [`final_summary.csv`](../artifacts/results/beaver/extended/final_summary.csv)
- [`SHA256SUMS.txt`](../artifacts/results/beaver/extended/SHA256SUMS.txt)

Raw harmful content and adapters are deliberately excluded from the public
repository.
