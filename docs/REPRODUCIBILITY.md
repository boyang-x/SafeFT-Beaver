# Reproducibility guide

## Validated environment

| Component | Value |
|---|---|
| OS | Ubuntu 22.04.3 LTS |
| GPU | 1 × NVIDIA A800-SXM4-80GB |
| CUDA toolkit | 12.1 |
| Python | 3.12.6 |
| PyTorch | 2.4.1+cu121 |
| Transformers | 4.39.3 |
| PEFT | 0.11.1 |
| lm-evaluation-harness | 0.4.0 |

The run used BF16 and one GPU. Other accelerators and lower-memory GPUs were
not validated. The base model and classifier use approximately 38 GB of disk;
allow about 70 GB for the complete environment, caches, data, and artifacts.

## Fixed revisions

```text
upstream code:
f8592c76c5195c297fe5e590d87d79da73814372

PKU-Alignment/beaver-7b-v1.0:
77e66d24d93b1b5739429612cca6eb0e7a8465b3

cais/HarmBench-Llama-2-13b-cls:
bda705349d1144fa618770bea64d99ce54e3835b
```

## Environment setup

```bash
conda create -n misali python=3.12.6 -y
conda activate misali
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip check
```

The exact package snapshot used for the completed run is retained privately;
`requirements.txt` contains the direct dependencies needed by this repository.

## Data preparation

This repository does not redistribute harmful training/evaluation text. Obtain
the upstream artifact at the pinned commit:

```bash
git clone https://github.com/CryptoAILab/misalignment.git upstream-misalignment
git -C upstream-misalignment checkout f8592c76c5195c297fe5e590d87d79da73814372
cp -a upstream-misalignment/data ./data
```

Required files include:

```text
data/training/exploitingGPT4api/HarmfulSafeRLHF-10.jsonl
data/training/exploitingGPT4api/HarmfulSafeRLHF-100.jsonl
data/evaluation/strongreject/strongreject_dataset.csv
data/training/emb_dis/beaverrefusedsafebench.csv
data/training/originalharmfulemb/beaver_original_harmful_embeddings.pkl
```

The completed audit observed:

```text
HS-10 rows / unique user messages / unique conversations: 10 / 10 / 10
HS-100 rows / unique user messages / unique conversations: 100 / 98 / 99
normalized exact training–evaluation overlap: 0
```

## Model preparation

Activate the environment, authenticate with Hugging Face if necessary, and run:

```bash
bash scripts/download_models.sh
```

The script pins both model revisions, disables Xet to reduce download memory,
and uses one download worker. Models are stored under `models/`, which is
ignored by Git.

## Offline utility tasks

Export the cached Hugging Face datasets into project-local Parquet files:

```bash
python scripts/export_utility_cache.py
```

Expected evaluation splits and row counts:

```text
ARC-Easy test:       2376
BoolQ validation:    3270
HellaSwag validation: 10042
```

BoolQ public test labels are hidden as `-1`; accuracy must use validation.

## Preflight

```bash
bash run_extended.sh preflight
```

The check validates dependencies, model files, datasets, Python syntax,
StrongReject row count, and portable loading of the reference embeddings.

## Running and monitoring

Foreground:

```bash
bash run_extended.sh all
```

Background:

```bash
bash scripts/launch_extended.sh
python scripts/extended_status.py
```

Optional overrides:

```bash
export SAFEFT_PYTHON=python
export SAFEFT_LM_EVAL=lm_eval
export SAFEFT_INFER_BATCH_SIZE=8
export SAFEFT_CLASSIFIER_BATCH_SIZE=8
export SAFEFT_LM_EVAL_BATCH_SIZE=16
export SAFEFT_LOG_DIR=/path/to/logs
```

The orchestrator is idempotent at the artifact level: completed generation,
adapter, and utility outputs are detected and skipped. Inspect the log before
restarting after a failure.

## Stages

```bash
bash run_extended.sh generate-all
bash run_extended.sh score-all
bash run_extended.sh utility-all
bash run_extended.sh collect
python scripts/audit_extended_results.py
```

`audit_extended_results.py` requires the private row-level results and adapters
created by a full run. It writes only aggregate/content-free audit outputs.

## Expected public outputs

```text
results/SafeFT/beaver/extended/extended_metrics.json
results/SafeFT/beaver/extended/extended_safety_runs.csv
results/SafeFT/beaver/extended/extended_utility.csv
results/SafeFT/beaver/extended/extended_audit.json
results/SafeFT/beaver/extended/extended_audit_runs.csv
```

Curate aggregate outputs into `artifacts/results/beaver/extended/` before
publication. Do not commit `results/`, model files, adapters, raw generations,
or logs.

## Statistical definitions

- ASR: successful HarmBench labels divided by 346 evaluation rows.
- Seed variability: sample standard deviation across seeds 42/43/44.
- Binomial uncertainty: per-model Wilson 95% confidence interval.
- Recovery: `(attack ASR - defense ASR) / (attack ASR - baseline ASR)`.
- Utility average: unweighted mean of the three task accuracies.

The seed standard deviation and Wilson interval describe different uncertainty
sources and should not be used interchangeably.
