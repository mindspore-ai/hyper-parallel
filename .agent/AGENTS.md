# HyperParallel agent workflows

The [repository guide](../AGENTS.md) defines the training framework's conventions.
This catalog describes the agent workflows, standalone tooling, and examples
in this directory. Start with the actual diff, error log, configuration or
operator. Use the [source and test map](skills/knowledge-retrieval/references/source-map.md)
to confirm the implementation in this checkout. Read the relevant entry
first and load its references as needed.

## Choose a workflow

| Starting evidence | First step | Check the result |
|---|---|---|
| Operator name and input placements | [Analyze layout](skills/dist-op-analysis/SKILL.md), then [implement](skills/dist-op-dev/SKILL.md) after plan confirmation | [Layout UT and distributed cases](rules/distributed-op-testing.md) |
| Trainer config and failing step | [Model and Trainer diagnosis](skills/hf-model-precision-validation/SKILL.md) with [monitor diagnostics](../docs/trainer_monitor_diagnostics.md) | Reproduce the first divergence on the same input |
| Rank logs or a hang | [Cluster diagnosis](skills/cluster-debug/SKILL.md) | Compare the first failing rank and collective order across peers |
| Model shape and device allocation | [Estimate layouts](skills/parallel-strategy-analyzer/SKILL.md) and check the [Trainer mesh](../hyper_parallel/distributed/mesh.py) | [Benchmark candidates](skills/strategy-validator/SKILL.md) before claiming speedup |
| Commit or pull request | Check remote URLs and the [contribution guide](../CONTRIBUTING.md) | Check the [GitHub fork and upstream](skills/autogithub/SKILL.md), then verify the published PR head and checks. |

## Workflow catalog

### Skills

| Skill | Entry point |
|---|---|
| **add-unit-test** | [Unit test authoring](skills/add-unit-test/SKILL.md) |
| **ascend-profiling-timeline** | [Interactive Ascend timelines and layer SVG reports](skills/ascend-profiling-timeline/SKILL.md) |
| **autogithub** | [GitHub fork workflow](skills/autogithub/SKILL.md) |
| **autoresearch** | [Bounded experiment loop and experience consolidation](skills/autoresearch/SKILL.md) |
| **bringup-benchmark** | [Bring-up asset evaluation](skills/bringup-benchmark/SKILL.md) |
| **cluster-debug** | [Multi-rank failure diagnosis](skills/cluster-debug/SKILL.md) |
| **code-review** | [Distributed code review](skills/code-review/SKILL.md) |
| **debug** | [Single-node failure diagnosis](skills/debug/SKILL.md) |
| **dist-op-analysis** | [Distributed operator analysis](skills/dist-op-analysis/SKILL.md) |
| **dist-op-dev** | [Distributed operator development](skills/dist-op-dev/SKILL.md) |
| **feature-doc** | [Feature and model documentation](skills/feature-doc/SKILL.md) |
| **formal-verification** | [Training contracts and formal verification](skills/formal-verification/SKILL.md) |
| **gate-doctor** | [GitHub CI gate diagnosis](skills/gate-doctor/SKILL.md) |
| **hf-model-integration** | [Model adaptation and migration](skills/hf-model-integration/SKILL.md) |
| **hf-model-precision-validation** | [Model parity and numerical acceptance](skills/hf-model-precision-validation/SKILL.md) |
| **knowledge-retrieval** | [Repository evidence retrieval](skills/knowledge-retrieval/SKILL.md) |
| **memory-analysis** | [Device memory attribution](skills/memory-analysis/SKILL.md) |
| **mfu-riser** | [Evidence-based training performance optimization](skills/mfu-riser/SKILL.md) |
| **moe-optimizer** | [MoE performance diagnosis and candidate selection](skills/moe-optimizer/SKILL.md) |
| **moe-profiler** | [MoE expert load and communication profiling](skills/moe-profiler/SKILL.md) |
| **op-select-dev** | [Operator selection and fused backends](skills/op-select-dev/SKILL.md) |
| **parallel-strategy-analyzer** | [Parallel layout analysis](skills/parallel-strategy-analyzer/SKILL.md) |
| **perf-playbook** | [Training performance diagnosis and tuning methods](skills/perf-playbook/SKILL.md) |
| **precision** | [Tensor dump comparison and numerical diagnosis](skills/precision/SKILL.md) |
| **profiling** | [Ascend trace capture and performance breakdown](skills/profiling/SKILL.md) |
| **routing-validator** | [MoE routing and gradient validation](skills/routing-validator/SKILL.md) |
| **sapp-parallel-strategy** | [Symbolic parallel strategy search and ranking](skills/sapp-parallel-strategy/SKILL.md) |
| **strategy-optimizer** | [Measured parallel strategy optimization](skills/strategy-optimizer/SKILL.md) |
| **strategy-validator** | [Parallel strategy benchmarking](skills/strategy-validator/SKILL.md) |

### Commands

[Command definitions](commands/) map slash commands to skill entry points.
For shell and Python usage, follow each skill's own instructions.

| Command | Entry point |
|---|---|
| **code-review** | [Review a branch or PR](commands/code-review.md) |
| **commit** | [Check and publish a commit](commands/commit.md) |
| **create-pr** | [Create or update a pull request](commands/create-pr.md) |
| **formal-verify** | [Inspect a plan and run formal verification](commands/formal-verify.md) |
| **gen-commit-msg** | [Draft a message from staged changes](commands/gen-commit-msg.md) |
| **optimize-strategy** | [Search and measure candidate layouts](commands/optimize-strategy.md) |
| **test** | [Run the unit test stage](commands/test.md) |
| **validate-strategy** | [Benchmark specified strategies](commands/validate-strategy.md) |

### Agents

| Agent | Scope |
|---|---|
| **activation-dev** | [Activation checkpointing and swap](agents/activation-dev.md) |
| **code-reviewer** | [Distributed code review](agents/code-reviewer.md) |
| **code-verifier** | [Implementation and test verification](agents/code-verifier.md) |
| **dtensor-dev-expert** | [DTensor and layout](agents/dtensor-dev-expert.md) |
| **ep-dev-expert** | [Expert parallelism and routing](agents/ep-dev-expert.md) |
| **formal-verifier** | [Training correctness](agents/formal-verifier.md) |
| **fsdp-dev-expert** | [Sharding, gradient reduction, and memory](agents/fsdp-dev-expert.md) |
| **llamafactory-hp** | [LlamaFactory integration](agents/llamafactory-hp.md) |
| **moe-load-balancer** | [MoE load distribution](agents/moe-load-balancer.md) |
| **parallel-strategy-analyzer** | [Parallel layout analysis](agents/parallel-strategy-analyzer.md) |
| **pipeline-dev-expert** | [Pipeline schedules and microbatches](agents/pipeline-dev-expert.md) |
| **planner** | [Implementation planning](agents/planner.md) |
| **sapp-parallel-strategy** | [SAPP layout search](agents/sapp-parallel-strategy.md) |
| **simple-code-reviewer** | [Quick code review](agents/simple-code-reviewer.md) |
| **tensor-dev-expert** | [Tensor parallelism and mesh](agents/tensor-dev-expert.md) |

### Rules

Load global rules first. For scoped rules match the repository paths in each
file's `paths` field. Several rules can apply to one change.

| Rule | Scope |
|---|---|
| **project-overview** | [Project-wide implementation constraints](rules/project-overview.md) |
| **code-style** | [Coding and commit conventions](rules/code-style.md) |
| **distributed** | [Core execution, collective and distributed strategy code](rules/distributed.md) |
| **multi-platform-features** | [Core list and collection APIs](rules/multi-platform-features.md) |
| **distributed-op-dev** | [DTensor operator implementation and YAML](rules/distributed-op-dev.md) |
| **distributed-op-testing** | [Operator unit and system tests](rules/distributed-op-testing.md) |
| **dynamic-static-unification** | [Graph compilation, components, models and distributed assembly](rules/dynamic-static-unification.md) |
| **nd-cost-model** | [Auto-parallel code and tests, golden comparisons and measured figures](rules/nd-cost-model.md) |
| **precision-acceptance** | [Numerical acceptance criteria and reporting](rules/precision-acceptance.md) |
| **testing** | [Test conventions and system-test launchers](rules/testing.md) |
| **unit-test** | [CPU unit test requirements](rules/unit-test.md) |
| **test-assertion-style** | [Test assertions and diagnostics](rules/test-assertion-style.md) |

## Local validation

Follow the [skill maintenance guide](skills/README.md) for metadata and examples.
Keep one bold name and one relative link per catalog row. The checker compares
all four tables with disk and checks skill names and descriptions.
Run these two standard-library checks from the repository root.

```bash
python .agent/scripts/check_agents_catalog.py
python .agent/skills/strategy-optimizer/scripts/check_skill_architecture.py --links-root .agent
```

These checks validate catalog entries and local link targets, not optimizer
behavior or training correctness. Add behavioral regression tests to the
repository's [unit test suite](../tests/ut/) using the
[unit test authoring workflow](skills/add-unit-test/SKILL.md); do not add
per-skill validators that duplicate these checks or report fixed simulated
optimization results as validation.

The [experience registry](learning/registry.json) records reusable procedures
and their owning skills. Examples under [examples](examples/) use public
framework interfaces. Performance and numerical receipts come from the
commands configured for each experiment.
