<!-- markdownlint-disable MD033 MD041 -->
<!-- The branded README header and QR images use HTML for layout and sizing. -->

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/hyperparallel-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/hyperparallel-light.svg">
    <img src="docs/images/hyperparallel-light.svg" alt="HyperParallel" width="50%">
  </picture>

[![WeChat community](https://img.shields.io/badge/WeChat-64A519?style=flat&logo=wechat&logoColor=07C160)](#parallel-training-system-sig)
[![HyperParallel on REDnote](https://img.shields.io/badge/REDnote-FF2442?style=flat&logo=xiaohongshu&logoColor=white)](#hyperparallel-technical-blog)
[![Documentation](https://img.shields.io/badge/Document-0088CC?style=flat&logo=readthedocs&logoColor=white)](docs/index.md)
[![Papers](https://img.shields.io/badge/Papers-red?style=flat&logo=arxiv&logoColor=white)](#-technical-reports)
  <h3>Simplify SuperPoD Programming &nbsp;·&nbsp; Unleash Parallel Computing Power</h3>

  <p><strong>English</strong> | <a href="README.zh.md">简体中文</a></p>

  <p>
    <a href="#-quick-start">Quick Start</a>
    &emsp;·&emsp;
    <a href="#-supported-models">Supported Models</a>
    &emsp;·&emsp;
    <a href="docs/index.md">Documentation</a>
    &emsp;·&emsp;
    <a href="docs/api/api_reference.md">API Reference</a>
    &emsp;·&emsp;
    <a href="#-technical-reports">Technical Reports</a>
  </p>
</div>

---

## Introduction

HyperParallel provides distributed parallel acceleration for Ascend SuperPoDs. Designed for resource pooling, peer-to-peer architectures, hierarchical network topologies, and FP8 low-precision formats, it spans cluster-level distributed parallelism and on-chip multicore parallelism. It supports pooled management of CPU DRAM and NPU HBM, topology-aware scheduling, communication path planning, and FP8 mixed-precision training.

---

## Core Design

- **Decoupling model code from system optimization**: HyperParallel separates parallelism, recomputation, and offload from model code and injects them through declarative interfaces. Its parallel paradigms cover cluster SPMD, cluster MPMD, and on-chip multicore MPMD for large language and multimodal model training.

- **Hugging Face ecosystem compatibility**: HyperParallel reads Hugging Face model configurations and pretrained weights directly and reuses existing Transformers model implementations. After model creation, HyperParallel declaratively injects distributed logic such as parallelism, recomputation, and operator replacement.

- **End-to-end determinism**: HyperParallel supports determinism across computation, communication, data preprocessing, and random number generation, with bitwise alignment validation for supported models. Deterministic mode may incur a performance cost, but helps reproduce training results, detect silent data corruption (SDC), and diagnose issues.

- **Hybrid dynamic and static execution**: Static graphs facilitate compute-communication overlap, memory analysis, and execution scheduling, but full dynamic-to-static conversion places substantial demands on model syntax and compiler capabilities. HyperParallel supports constrained, local dynamic-to-static conversion on top of eager execution.

---

## 📣 Latest News

- [Nov. 26, 2026]: [HyperParallel accelerates VeOmni training on Ascend NPUs](https://github.com/ByteDance-Seed/VeOmni)
- [Nov. 12, 2026]: [Qwen/Qwen3-Omni-30B-A3B model support](hyper_parallel/models/qwen3_omni/recipe/qwen3_omni_single.yaml)
- [Oct. 15, 2026]: [DeepSeek-V4.1-Flash model support](docs/deepseek_v41_article/README.md)
- [Oct. 9, 2026]: [moonshotai/Kimi-K2.6 model support](hyper_parallel/models/kimi_k26/README.md)
- [Aug. 25, 2026]: [Qwen/Qwen3-30B-A3B model support](examples/training_demo/README.md#full-pretrained-model)

---

<a id="supported-models"></a>

## 🤖 Supported Models

See the [model roadmap](https://github.com/mindspore-ai/hyper-parallel/issues/1305) for detailed capabilities and ongoing work.

| Model | Example configuration / documentation |
|---|---|
| Qwen3 | [Model entry](hyper_parallel/models/qwen3) |
| Qwen3-MoE | [Recipes](hyper_parallel/models/qwen3_moe/recipes) |
| Qwen3-VL-MoE | [Model adapter](hyper_parallel/models/qwen3_vl_moe) |
| Qwen3-Omni | [Model adapter](hyper_parallel/models/qwen3_omni) |
| Qwen3.5 Dense | [Model entry](hyper_parallel/models/qwen3_5) |
| Qwen3.5-MoE | [Model entry](hyper_parallel/models/qwen3_5_moe) |
| DeepSeek-V3 | [Recipes](hyper_parallel/models/deepseek_v3/recipes) |
| DeepSeek-V3.2 | [Recipes](hyper_parallel/models/deepseek_v32/recipes) |
| DeepSeek-V4.1 | [Text configuration](examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml) · [Multimodal configuration](examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml) |
| Kimi-K2.6 | [Recipes](hyper_parallel/models/kimi_k26/recipes) |
| openPangu-2.0 | [Repository](https://gitcode.com/ascend-tribe/openPangu-2.0-Training) |

---

<a id="installation"></a>

## 🛠️ Installation

See the [Installation Guide](docs/installation.md) for installation methods, source build options, and environment requirements.

---

## 🚀 Quick Start

### Launch Model Training with HyperParallel

Run the single-node, eight-device training example provided in [`hyper_parallel/models/qwen3_moe/recipes/train.yaml`](hyper_parallel/models/qwen3_moe/recipes/train.yaml):

```bash
torchrun --standalone --nproc_per_node=8 \
  scripts/train_lm.py hyper_parallel/models/qwen3_moe/recipes/train.yaml
```

Additional command-line arguments override configuration values by YAML field path, without modifying the configuration file:

```bash
torchrun --standalone --nproc_per_node=8 \
  scripts/train_lm.py hyper_parallel/models/qwen3_moe/recipes/train.yaml \
  --model.pretrained_model_name_or_path=/path/to/model \
  --training.train_iters=10
```

See [Training Configuration and Components](hyper_parallel/models/README.md) for field definitions and parsing rules.

KDA/GDN Triton backends use the official FLA `v0.6.0` release; Ascend C backends use
the official FLA-NPU `26.10.0+feature` release.
See [backend installation](hyper_parallel/components/functional/README.md#linear-attention-backends)
and [linear-attention CP configuration](docs/guide/linear_attention_tnd_cp.md) for supported protocols and runtime requirements.

### Use the HyperParallel Core API

The following example applies `fully_shard` on a data-parallel DeviceMesh to shard model parameters:

```python
from hyper_parallel import fully_shard, init_device_mesh

dp_mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=dp_mesh)
```

See the [Feature Guides](docs/index.md#feature-guides) for TP, CP, EP, and PP combinations, and the [API Reference](docs/api/api_reference.md) for public interfaces.

---

## 📖 Documentation

- [Documentation Center](./docs/index.md) — Documentation index and navigation
- [Training Configuration and Components](hyper_parallel/models/README.md) — TrainerConfig fields, module structure, and component documentation
- [Installation Guide](docs/installation.md) — Source builds and dependencies
- [Feature Guides](./docs/index.md#feature-guides) — Parallelism and training capabilities
- [API Reference](./docs/api/api_reference.md) — Interfaces organized by feature
- [FAQ and Troubleshooting](./docs/faq.md) — Common issues and solutions
- [AI-Assisted Development](./AGENTS.md) — Instructions for AI-assisted development
- [Contributing](CONTRIBUTING.md) — Contribution workflow, testing, review, and releases
- [Release Notes](./hyper_parallel_v1.0.0_release_notes.md) — Version history

---

## Releases

HyperParallel uses semantic versioning and targets one beta release per month and one stable release per quarter.
Before publishing a stable release, maintainers review the candidate, verify that its wheels build against the target
glibc version, and confirm that the full test suite passes. The [release process](docs/contributing/release.md)
covers the maintenance commitment, PyTorch compatibility, and release criteria.
Published wheels and release notes are available on [GitHub Releases](https://github.com/mindspore-ai/hyper-parallel/releases).

---

## 🤝 Join Us

Issues and pull requests are welcome. Start with the [Contribution Guide](CONTRIBUTING.md) for development setup, testing, review, and the community release workflow.

<table width="100%" border="0">
  <tr>
    <td width="50%" align="center" valign="top">
      <p>
        <a id="parallel-training-system-sig" href="https://www.mindspore.cn/sig/Parallel%20Training%20System">
          <strong>Parallel Training System SIG</strong>
        </a>
      </p>
      <p>
        <img src="./docs/images/parallel_training_system_sig_wechat.png" alt="Parallel Training System SIG WeChat group QR code" width="220" />
      </p>
      <p>Scan to join the WeChat group and discuss HyperParallel with other developers.</p>
    </td>
    <td width="50%" align="center" valign="top">
      <p>
        <a id="hyperparallel-technical-blog" href="https://www.xiaohongshu.com/user/profile/632483ca00000000230273e6">
          <strong>HyperParallel Technical Blog</strong>
        </a>
      </p>
      <p>
        <a id="xiaohongshu-qrcode"></a>
        <img src="./docs/images/hyperparallel_xiaohongshu.png" alt="HyperParallel REDnote technical blog QR code" width="220" />
      </p>
      <p>Scan to follow <code>hyperparallel</code> on REDnote for technical articles and practical tips.</p>
    </td>
  </tr>
</table>

---

<a id="technical-reports"></a>

## 📄 Technical Reports

1. W. Xue et al., “HyperInfraRSI: Evidence-Guided Optimization of Distributed Model Training,” [arXiv:2612.05885](https://arxiv.org/abs/2612.05885), 2026.
2. Rubén Coll Sánchez et al., “AMAI: Algebraic Modelling of Distributed AI Computations for Symbolic Performance Analysis,” [SC26-W](https://www.computer.org/csdl/proceedings-article/sc-w/2026/122100c690/2lkuGIXkQh2), 2026.
3. M. Sun et al., “HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods,” [arXiv:2609.21594](https://arxiv.org/abs/2609.21594), 2026.
4. C. Li et al., “HyperParallel-Mpipe: A Composable Algebra System for Optimizing MLLM Training over Supernode Clusters,” [arXiv:2607.03229](https://arxiv.org/abs/2607.03229), 2026.
5. Z. Jin et al., “HyperParallel-MoE: Multi-Core Interleaved Scheduling for Fast MoE Training on Ascend NPUs,” [arXiv:2605.23764](https://arxiv.org/abs/2605.23764), 2026.
6. X. Zhang et al., “HyperParallel: A Supernode-Affinity AI Framework,” [arXiv:2603.03731](https://arxiv.org/abs/2603.03731), 2026.
7. F. Liu et al., “HyperOffload: Graph-Driven Hierarchical Memory Management for Large Language Models on SuperNode Architectures,” [arXiv:2602.00748](https://arxiv.org/abs/2602.00748), 2026.

---

## Acknowledgments

We thank the following partners and projects for their work and support:

- [Pengcheng Laboratory](https://www.pcl.ac.cn/)
- [LlamaFactory](https://github.com/hiyouga/LlamaFactory)

---

## Citation

If you use HyperParallel in your research, please cite the [HyperParallel-FSDP paper](https://arxiv.org/pdf/2609.21594).

```bibtex
@misc{sun2026hyperparallelfsdptopologyawarefullysharded,
  title = {{HyperParallel-FSDP}: Topology-Aware Fully Sharded Training with Layout-Driven {Muon} on {Ascend SuperPods}},
  author = {Mo Sun and Yifan Yao and Yanwei Liu and Luobin Liu and Zhenzhang Yang and
            Kaisheng Wang and Xiangyu Meng and Chen Li and Xizheng Pang and Huilan Li and
            Xinglei Xu and Yushi Cui and Xinyao Lin and Kaiqi Chen and Jie Zhang and Zeke Wang and Teng Su},
  year = {2026},
  eprint = {2609.21594},
  archivePrefix = {arXiv},
  primaryClass = {cs.DC},
  url = {https://arxiv.org/abs/2609.21594}
}
```

---

## ⚖️ License

[Apache 2.0 License](LICENSE)
