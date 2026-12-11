# HyperParallel — AGENTS.md

## Project Overview

HyperParallel is an **easy-to-use, high-performance distributed parallel acceleration library** for distributed model training, inference and reinforcement learning. It provides unified abstractions for DP, FSDP/HSDP, TP, EP, CP, PP, activation checkpoint/swap, and parameter/optimizer offload. Hybrid strategies combine freely.

Primary target hardware: **Ascend NPU and Nvidia GPU**. Primary framework: **PyTorch**.

---

## HyperParallel-RL Entry

- For RL-owned code, tests, docs, or agent rules, start with [`.agent/rules/hyper-rl.md`](.agent/rules/hyper-rl.md). It is the sole RL entry.
- RL rules do not apply to other HyperParallel modules. Handle a required main-project change separately under that module's rules.
- Use the [RL architecture](docs/rl-architecture.md), [feature navigation](docs/rl-navigation.md), and [module map](.agent/rules/rl/module-map.md) to locate boundaries, implementation/test traces, and ownership.
- RL unit tests live in `tests/ut/rl/`, system tests in `hyper_parallel/rl/tests/st/`, and shared recipes in `tests/common/rl_st_cases.py`. RL ST is run explicitly and is temporarily outside the main-project PR gate. Follow the repository testing rules as well.

---

## Training Performance / MFU Entry

- For any task whose goal is training throughput, step time, MFU or HFU, or a numerical failure met
  on the way, start with [`.agent/rules/perf-rsi.md`](.agent/rules/perf-rsi.md). It says which
  skill runs each kind of experiment and which receipts prove it ran.
- Check the receipts of every round with `python .agent/scripts/rsi_check.py <run-dir>` and look up
  earlier cases by symptom with `python .agent/scripts/rsi_learning.py lookup --query "<symptom>"`.

---

## Dev Commands

```bash
# Editable install (required so edits to this repo are what Python imports)
cd /path/to/hyper-parallel && pip install -e .

# Verify import path points at this checkout (not a stale worktree / site-packages copy)
python -c "import hyper_parallel, os; print(hyper_parallel.__file__)"

# Unit tests (no multi-card)
pytest -vs tests/ut

# Lint / commit / PR (GitCode fork workflow)
python3 .agent/skills/autogit/scripts/autogit.py check
python3 .agent/skills/autogit/scripts/autogit.py commit -m "feat: ..."
python3 .agent/skills/autogit/scripts/autogit.py pr

# AGENTS.md Skills/Agents table vs disk (also in: autogit check / autogit commit).
# Non-zero exit is blocking. Run it whenever the diff touches *.md.
# Check changed documentation links separately; this script only checks catalogs.
python3 .agent/scripts/check_agents_catalog.py
```

Distributed ST helpers: `torchrun_case()` via `tests.common.distributed_launcher`, or `parallel_case` (see `.agent/rules/testing.md`).

---

## Env Gotchas / Do Not

- **Editable must track this tree.** If `pip show hyper_parallel` shows another path (e.g. a deleted `.worktrees/...`), re-run `pip install -e .` from repo root. Do not rely on `PYTHONPATH` alone.
- **Torch-only.** Every module uses native Torch APIs (`torch.distributed`, `torch.Tensor`, autograd)
  directly; do not introduce a framework-dispatch abstraction.
- **Collectives.** Use `torch.distributed` directly, or the thin wrappers in
  `hyper_parallel/core/utils/communication.py` and `hyper_parallel/core/dtensor/_utils.py`.
- **Never** invent Jenkins build numbers or force-push shared branches in agent workflows.
- Hard distributed rules (canonical): `.agent/rules/project-overview.md` + `.agent/rules/distributed.md` — do not restate long-form elsewhere; link instead.

---

## Key Modules

| Module | Location | Purpose |
|--------|----------|---------|
| **RL** | `hyper_parallel/rl/` | Synchronous LLM RL runtime with Qwen3, GRPO and PPO |
| **DTensor** | `core/dtensor/` | Local shard + DeviceMesh + Placements; redistribution cache |
| **Shard** | `core/shard/` | `custom_shard` / YAML ops + `parallel_*.py` |
| **Tensor parallel** | `core/tensor_parallel/` | `parallelize_module()`, `ParallelStyle`, mesh context |
| **FSDP / HSDP** | `core/fully_shard/` | Param shard/unshard; HSDP under same tree (`hsdp_*.py`) |
| **Pipeline** | `core/pipeline_parallel/` | Torch-only stage schedule, micro-batch, P2P |
| **Activation** | `core/activation_checkpoint/`, `core/activation_memory/` | SAC + activation swap |
| **Checkpoint** | `core/distributed_checkpoint/` | Distributed save/load |
| **Collectives** | `collectives/cc.py` | Process groups |
| **Tests** | `tests/ut/`, `tests/torch/` | UT + distributed ST |

---

## Coding Conventions

> Full details: `.agent/rules/code-style.md` (global hard constraint).

- Apache 2.0 header on `.py` (lines 1–16); PEP 8 / ~120 cols; Google-style docstrings; type hints on public APIs
- Imports at module top; the platform-backend lazy-import exception no longer applies
- Load `code-style.md` before generate / edit / commit / review; auto-fix before proceeding

---

## Testing

> Full details: `.agent/rules/testing.md`. How-to for new UT: skill `add-unit-test`.

- **Runner:** pytest; `@arg_mark` (`tests/common/mark_utils.py`) is **ST only** — do not use it in UT
- **Authoring:** prefer `unittest.TestCase` where existing UT does (pytest still runs them)
- UT: `tests/ut/` — no distributed setup
- ST: `torchrun_case` / `parallel_case` (multi-card) — **launchers must not import** `torch` / `hyper_parallel` (see testing.md § ST launcher import rule)

---

## Key Implementation Notes

> Canonical detail: `.agent/rules/distributed.md`. Review examples: `.agent/skills/code-review/distributed-guidelines.md` (not a second SoT).

Highest-risk reminders (see rules for full text):

1. **DTensor** — `is_partial()` is a method; `reduce_partial` before `redistribute`; YAML op registry; `SkipDTensorDispatch` in grad hooks
2. **Memory** — `resize_(0)` after free; null consumed `grad`; clear PP recv buffers per micro-batch; swap wait_load/offload
3. **Streams** — `handle.wait()` before reading async output; event sync across streams; sync after `non_blocking=True`

---

## Git Workflow

- Conventional Commits (`feat:` / `fix:` / `docs:`), **~80-char** subject, imperative (see `.agent/rules/code-style.md` § Commit Convention; code line width is ~120)
- Squash WIP before opening PR; use **autogit** for GitCode fork + upstream
- Keep exactly one commit per PR. Amend subsequent fixes into that commit. Back up before rewriting history and use `--force-with-lease` with the expected remote SHA when updating the PR's own source branch.
- Optional git hook: copy `.agent/hooks/commit-msg` → `.git/hooks/commit-msg` (rejects AI attribution trailers; `autogit` also checks)

---

## Hooks (harness-specific)

Configured in `.agent/settings.json` (Claude Code–style `PostToolUse` matchers). Scripts under `.agent/hooks/`:

| Hook | When | Purpose |
|------|------|---------|
| `enforce-code-style.sh` | After Write/Edit | Style guard on edited files |
| `check-op-yaml.sh` | After Write/Edit | Op YAML ↔ impl pairing checks |
| `commit-msg` | git `commit-msg` (manual install) | Block AI attribution trailers |

**Target harness today:** Claude Code–compatible agent settings consuming `.agent/settings.json`. Other IDEs may not run these hooks — treat **autogit check / pre-commit / CI** as the cross-tool fallback. Do not assume hooks fire outside that harness.

---

## AI Agent Configuration (`.agent/`)

**Layering:** `AGENTS.md` = ambient law · `rules/` = path-scoped constraints · `skills/` = invocable workflows (SoT for procedures) · `agents/` = thin personas / quick advisors (must not duplicate skill formulas).

### Skills

The full catalog with entry links is [`.agent/AGENTS.md`](.agent/AGENTS.md).

| Skill | Description | Usage |
|-------|-------------|-------|
| **autogit** | GitCode fork: commit, PR, status, squash, lint/test gates | `/commit`, `/create-pr`, `/test`, … |
| **code-review** | Full distributed review (stream/memory/DTensor/collectives) | `/code-review` |
| **dist-op-analysis** | Operator analysis → plan (human confirm) | called before dist-op-dev |
| **dist-op-dev** | Implement + test from confirmed plan | `/dist-op-dev` |
| **op-select-dev** | OpSelect operator families, fused backends, module call sites and precision acceptance | `$op-select-dev` / OpSelect 算子接入与验收 |
| **gate-doctor** | GitCode PR gate diagnose → autofix to green | 门禁 / autofix / `/retest` |
| **parallel-strategy-analyzer** | DP/FSDP/TP/PP/EP/CP strategy + cost estimate | `/parallel-strategy-analyzer` |
| **sapp-parallel-strategy** | Layout for a job on Ascend dies, every valid layout priced by ND: the pick, the next two, why | `$sapp-parallel-strategy` (Codex), `/sapp-parallel-strategy` |
| **add-unit-test** | How-to for `tests/ut` (procedures) | when adding UT / coverage |
| **hf-model-integration** | Integrate HF-native or HF-component custom models through model-owned adapters | model onboarding / functional bring-up |
| **hf-model-precision-validation** | Validate model precision; diagnose general Trainer baseline, data, loss/gradients, EP and performance | numerical acceptance / Trainer diagnosis |
| **ascend-profiling-timeline** | Interactive Ascend timelines and per-layer SVG reports from profiler exports | 时间线 / 逐层耗时图 |
| **autoresearch** | Bounded autonomous-experiment loop: benchmark + gate + keep/discard/crash + bookkeeping | 自动实验 / 算子调优迭代 / autoresearch |
| **bringup-benchmark** | Agent-level ruler for the bring-up assets: deterministic check suite × model catalog, clean-room trial scoring, calibration (minimum detectable difference), three-valued A/B, self-checks | 资产 A/B / 基准评测 / asset benchmark |
| **cluster-debug** | Read-only multi-rank failure diagnosis: per-rank logs/plog/py-spy, first real error, fault classes | 集群调试 / HCCL 超时 / 多卡挂死 |
| **debug** | Single-node debug SOP: scope, inputs, flow, fix/verify constraints, stop conditions | debug / 单机调试 / bug 定位 |
| **feature-doc** | Author / update a feature or model design document from a fixed template (new or update path) | 特性文档 / 设计说明书 / 需求串讲 |
| **formal-verification** | Official FM-Agent integration for training contracts and reproduced correctness bugs | `/formal-verify`, specification-driven bug hunting |
| **knowledge-retrieval** | Answer from the repo: search rules/docs/code/tests, rank by authority, cite the source | 知识检索 / 查文档 / 这个报错是什么 |
| **memory-analysis** | NPU memory snapshot breakdown: static/dynamic, peak tensor composition, recompute saving, to HTML | 显存分析 / 显存拆解 / OOM 定位 |
| **mfu-riser** | Bounded whole-job MFU loop: frozen workload, precheck/benchmark/profile/validate/cleanup trials, keep/discard/crash receipts, acceptance and confirmation | MFU 提升 / 整机性能实验 / `mfu_riser.py trial` |
| **moe-optimizer** | Closed-loop MoE optimization: diagnose imbalance/overhead, validate, refine EP/TP/capacity/routing | MoE 负载不均衡优化 / MoE 训练性能 |
| **moe-profiler** | Extract MoE training facts only: expert load distribution, All-to-All overhead, routing integrity, gradient flow | MoE profiling / 专家负载分布 / All-to-All 通信开销 |
| **perf-playbook** | 手段→场景 map, fused-op & CANN/PTA refs, operator-level climb methodology, utilization conventions & acceptance targets, optimizer-overhead accounting, tuning-summary template | 性能调优 / 调优手段选择 / MFU target / 调优总结 |
| **precision** | Precision dump compare (msprobe) + nan/spike/diverge triage + report | 精度比对 / 精度对齐 / 精度问题定位 |
| **profiling** | Collect Ascend profiling + step breakdown (compute / uncovered comm / free, optimizer share) with cross-file consistency checks, to HTML | profiling / 性能拆解 / 瓶颈分析 |
| **routing-validator** | MoE routing correctness only: token conservation, expert-major order, gradient reach | 验证 MoE 路由正确性 / 检查 MoE 梯度流 |
| **strategy-optimizer** | PSA analysis + measured validation in an adaptive loop to settle a parallel strategy | `/optimize-strategy`, 新模型/新硬件选型 |
| **strategy-validator** | Benchmark candidate parallel strategies, extract metrics, pick the best measured one | `/validate-strategy`, PSA 推荐实测 |

For general Trainer startup, packing, loss/gradient, EP, checkpoint or performance diagnosis,
read [hf-model-precision-validation](.agent/skills/hf-model-precision-validation/SKILL.md)
and follow its Trainer diagnosis entry, which requires `docs/trainer_monitor_diagnostics.md`.
This routing does not apply to RL-owned diagnostics.

### Commands

| Command | Description |
| ------- | ----------- |
| `/commit` | `autogit commit` |
| `/test` | `autogit test` (pytest `tests/ut`) |
| `/create-pr` | `autogit pr` → upstream |
| `/code-review` | `code-review` skill (+ mandatory `code-style.md`) |
| `/gen-commit-msg` | Message only, no commit |

### Agents

| Agent | Role |
| ----- | ---- |
| **planner** | Read-only multi-file implementation plan |
| **code-verifier** | 5-phase verify: style/lint, tests, distributed semantics, report |
| **simple-code-reviewer** | Fast checklist only — not full `/code-review` |
| **code-reviewer** | Thin proxy → `skills/code-review` (full review) |
| **dtensor-dev-expert** | DTensor / layout / redistribute / op dispatch |
| **tensor-dev-expert** | `parallelize_module` / `ParallelStyle` / mesh |
| **fsdp-dev-expert** | FSDP/HSDP shard, grad reduce, memory lifecycle |
| **pipeline-dev-expert** | PP schedule, micro-batch, activation swap hooks |
| **ep-dev-expert** | Expert parallel / MoE routing |
| **activation-dev** | Activation recompute/swap + LlamaFactory ordering (details in `activation-dev-guide.md`) |
| **llamafactory-hp** | LlamaFactory integration surface (activation details → `activation-dev`) |
| **parallel-strategy-analyzer** | Thin proxy → `skills/parallel-strategy-analyzer` |
| **sapp-parallel-strategy** | Thin proxy → `skills/sapp-parallel-strategy` (layout advice priced by ND) |
| **formal-verifier** | Thin proxy → `skills/formal-verification` (training correctness + bug reproduction) |
| **moe-load-balancer** | Consumes `moe-profiler` output; recommends capacity_factor / expert_bias / top_k fixes |

### Rules (auto-applied by path)

| Rule | Scope |
| ---- | ----- |
| **project-overview** | Global — identity + hard-rule shortlist |
| **code-style** | Global |
| **distributed** | `core/**`, `collectives/**`, `**/fully_shard/**` |
| **multi-platform-features** | `core/**` — list/collection API contracts |
| **testing** | `tests/**` |
| **unit-test** | `tests/ut/**` — hard constraints; how-to → skill `add-unit-test` |
| **hyper-rl** | `hyper_parallel/rl/**`, RL docs and agent rules — sole RL entry; also consult it for migrated RL tests |
| **nd-cost-model** | `hyper_parallel/auto_parallel/**`, `tests/ut/auto_parallel/**`: golden before and after, measured figures |
| **distributed-op-dev** / **distributed-op-testing** / **test-assertion-style** | Op impl & tests (scoped) |
| **perf-rsi** | Training performance, MFU and numerical-failure work — skill per experiment kind, required receipts |
