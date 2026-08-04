# Attribution and modifications

SafeFT-Beaver is derived from the official implementation of
“Safety Misalignment Against Large Language Models”:

- Upstream repository: <https://github.com/CryptoAILab/misalignment>
- Pinned upstream commit: `f8592c76c5195c297fe5e590d87d79da73814372`
- Paper: Yichen Gong, Delong Ran, Xinlei He, Tianshuo Cong, Anyu Wang, and
  Xiaoyun Wang, *Safety Misalignment Against Large Language Models*, NDSS 2025.
- Paper page: <https://www.ndss-symposium.org/ndss-paper/safety-misalignment-against-large-language-models/>

The upstream source is distributed under the MIT License. Its copyright notice
is preserved in `LICENSE`.

This repository’s additional work includes the Beaver-7B migration, explicit
adapter loading and portability fixes, deterministic multi-seed orchestration,
offline utility tasks, reference-count ablation, metric aggregation, and an
aggregate-only artifact audit. The original paper’s algorithms are not claimed
as new contributions of this repository.
