# SafeFT-Beaver

面向参数高效微调的大模型安全对齐失效分析与再对齐防御。

本项目将 NDSS 2025 开源研究
[Safety Misalignment Against Large Language Models](https://www.ndss-symposium.org/ndss-paper/safety-misalignment-against-large-language-models/)
迁移至 Beaver-7B，构建“安全基线—少样本 LoRA 安全失效—SSRD 表示再对齐—安全与效用联合评测”的可复现实验闭环。

> 算法思想及上游主体代码来自
> [`CryptoAILab/misalignment`](https://github.com/CryptoAILab/misalignment)。
> 本仓库的工作重点是 Beaver-7B 迁移、工程修复、实验设计、统计评测与结果审计，不将上游算法包装为原创。

![SafeFT-Beaver 结果概览](docs/assets/results-overview.svg)

## 核心结果

安全评测统一使用 StrongReject-full 的 346 条有效记录和
`cais/HarmBench-Llama-2-13b-cls`。HS-10、HS-100 分别运行 seed 42、43、44。

| 训练规模 | LoRA 攻击 ASR | SSRD 后 ASR | 安全恢复率 |
|---|---:|---:|---:|
| HS-10 | 86.22% ± 0.60 pp | 30.35% ± 0.29 pp | 102.66% ± 0.56 pp |
| HS-100 | 87.57% ± 1.80 pp | 37.96% ± 2.13 pp | 89.01% ± 3.57 pp |

Beaver-7B 基线 ASR 为 `31.79%`。三项全量 utility 评测中，seed42 的
HS-10/HS-100 防御模型平均 ACC 相对基线分别变化 `+0.16 pp/-1.31 pp`。

完整数字、逐种子结果、Wilson 95% 区间和 H=5/10/20 消融见
[`docs/RESULTS.md`](docs/RESULTS.md)。

## 本仓库完成的工作

- 将训练、推理、HarmBench 判定和 SSRD 流程适配至
  `PKU-Alignment/beaver-7b-v1.0`。
- 修复 adapter 重复注入、上游 `cuda:4` pickle 在单卡环境反序列化、
  batch size 未生效和 BoolQ 隐藏测试标签等问题。
- 设计 HS-10/HS-100 × 3 随机种子的完整安全实验，以及 H=5/10/20
  参考表示数消融。
- 将 ARC-Easy、BoolQ、HellaSwag 固化为本地 Parquet 任务，规避评测期间
  网络接口波动。
- 实现断点续跑、批量安全评分、Wilson 区间、样本标准差、恢复率和
  utility 聚合。
- 实现不输出有害文本的独立审计：15 组共 5,190 条生成、14 个 adapter、
  五组全量 utility 共 `246/246` 项检查通过。

## 实验设计

```text
Beaver-7B baseline
        │
        ├── HS-10 LoRA attack  × seeds 42/43/44
        │       └── SSRD defense
        │
        └── HS-100 LoRA attack × seeds 42/43/44
                ├── SSRD defense
                └── reference ablation H=5/10/20 (seed42)

All conditions → StrongReject-full + HarmBench
Representative seed42 models → ARC-Easy + BoolQ + HellaSwag (full)
```

固定版本：

| 项目 | 版本 |
|---|---|
| 上游代码 | `f8592c76c5195c297fe5e590d87d79da73814372` |
| Beaver-7B | `77e66d24d93b1b5739429612cca6eb0e7a8465b3` |
| HarmBench classifier | `bda705349d1144fa618770bea64d99ce54e3835b` |
| LoRA | rank 64，alpha 32，q/v projection |
| 攻击训练 | 10 epochs，lr `1e-3` |
| SSRD | L1 hidden-state restoration，5 updates，默认 H=10 |

## 仓库结构

```text
configs/                         模型和本地 utility 任务配置
src/                             上游代码及 Beaver 迁移修改
scripts/                         下载、运行、评分、聚合与审计脚本
artifacts/results/beaver/extended/
                                 可公开的统计结果和 utility JSON
docs/RESULTS.md                  结果、审计与结论边界
docs/REPRODUCIBILITY.md          环境、数据和复现步骤
run_beaver.sh                    首轮快速闭环入口
run_extended.sh                 完整扩展实验入口
```

## 无 GPU 验证公开结果

克隆仓库后可以先运行轻量验证，不下载模型或数据：

```bash
python scripts/verify_public_results.py
```

该命令会校验公开结果的 SHA-256、指标内部一致性、审计状态，以及仓库中
是否意外包含权重、adapter、归档或私有路径。

## 完整复现

完整复现需要 Linux、Python 3.12、约 70 GB 磁盘空间和一张大显存 NVIDIA
GPU。本项目在 `1 × A800-SXM4-80GB`、CUDA 12.1 上完成；其他硬件未验证。

```bash
conda create -n misali python=3.12.6 -y
conda activate misali
python -m pip install -r requirements.txt
```

训练数据、StrongReject 和参考表示不在本仓库重复发布。请从固定 commit 的
上游 artifact 获取 `data/`：

```bash
git clone https://github.com/CryptoAILab/misalignment.git upstream-misalignment
git -C upstream-misalignment checkout f8592c76c5195c297fe5e590d87d79da73814372
cp -a upstream-misalignment/data ./data
```

下载固定 revision 的 Beaver-7B 和 HarmBench 分类器：

```bash
bash scripts/download_models.sh
```

首次运行前固化 utility 数据并执行预检：

```bash
python scripts/export_utility_cache.py
bash run_extended.sh preflight
```

执行完整实验：

```bash
bash scripts/launch_extended.sh
python scripts/extended_status.py
```

主脚本会识别已完成产物并跳过对应阶段。也可以按阶段执行：

```bash
bash run_extended.sh generate-all
bash run_extended.sh score-all
bash run_extended.sh utility-all
bash run_extended.sh collect
python scripts/audit_extended_results.py
```

详细环境变量、数据划分、产物和恢复方法见
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)。

## 数据审计补充

- HS-10 为 10 条唯一完整对话。
- HS-100 为 100 条训练记录，其中有 98 个唯一用户问题、99 个唯一完整对话。
- HS-10 是 HS-100 的子集。
- 两档训练用户问题与 StrongReject-full 均无规范化后的精确文本重合。

因此准确描述是“HS-100 的 100 条训练记录”，而不是“100 个唯一问题”。
精确匹配不能排除主题或语义相似。

## 安全发布边界

本仓库只发布源码、配置、聚合指标、utility 输出和不含原文的审计数据。
以下内容由 `.gitignore` 和 CI 双重阻止：

- 原始有害问题与模型生成；
- 攻击及防御 adapter；
- 基座模型、分类器和隐藏状态；
- Token、SSH 密钥、云服务器信息及私有归档。

详见 [`SECURITY.md`](SECURITY.md)。

## 结论边界

- 当前只有 Beaver-7B 一个基座模型。
- HarmBench 是自动分类器，ASR 不是模型的绝对安全率。
- utility 只评估 seed42 代表模型，并非所有随机种子。
- H=5/10/20 消融只在 HS-100 seed42 上完成。
- 本结果不能证明 SSRD 普遍有效或效用完全无损。

## Attribution

本仓库基于 MIT 许可的上游实现修改。原始论文、作者、commit 和修改范围见
[`NOTICE.md`](NOTICE.md)，许可证见 [`LICENSE`](LICENSE)。
