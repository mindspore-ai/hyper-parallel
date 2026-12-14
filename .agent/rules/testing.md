---
name: testing
description: Testing conventions and patterns — ST launcher must stay free of torch imports
paths:
  - tests/**
  - "*_test.py"
  - "test_*.py"
---

# Testing

## Framework

- **Runner:** pytest. Custom markers in `tests/common/mark_utils.py` (`@arg_mark`) are **ST only**; UT must not use them.
- **Authoring:** prefer `unittest.TestCase` where existing UT/shard-op UT does. Pytest runs those classes; do not invent a second parallel style without cause.
- Shard-op UT/ST extras: `.agent/rules/distributed-op-testing.md`. Assertion message style: `.agent/rules/test-assertion-style.md`. How-to for new UT: skill `add-unit-test`.

## Markers (ST Only)

Use `@arg_mark` on ST entry points. The [marker validator](../../tests/common/mark_utils.py) defines accepted values. **Do not add it to UT** — UT runs under plain pytest without
platform/level/card markers.

```python
@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",        # level0 through level4
    card_mark="allcards",       # onecard / allcards / dryrun / dryrun_only
    essential_mark="essential"
)
```

## Test Types

- **Unit tests** (`tests/ut/`): Run without distributed setup, no GPU required for logic tests
- **Torch distributed ST** (`tests/torch/**` launchers) spawn workers via `torchrun`. Some suites support CPU execution.
- [LlamaFactory adapter UT](../../tests/torch/integration/llamafactory/ut/) live under the integration tree.
  Run those explicitly when affected. The standard `tests/ut` command does not collect them.
- For a worker-only edit, run its owning launcher. Include the backend,
  rank count and case in the result. See the [operator example](distributed-op-testing.md)
  for separate CPU and NPU invocations.
- For [numerical comparisons](precision-acceptance.md), record the baseline,
  input, precision and tolerances. For [performance measurements](../skills/perf-playbook/SKILL.md),
  report the workload, warmup and measured steps separately.

## ST launcher import rule (mandatory)

**Goal:** pytest collection / parent launcher process must **not** pay `torch` /
`torch_npu` / `hyper_parallel` import cost just to spawn workers.
Workers still import frameworks normally.

### Do

- Spawn from launchers with:
  - `from tests.common.distributed_launcher import torchrun_case`
  - and/or `from tests.common.parallel_case import parallel_run, TorchCase`
- Keep `tests/torch/__init__.py` limited to package
  setup — **never** import `hyper_parallel` there.
- Put worker bodies in `_test_*.py` (or other non-`test_` modules). Launchers only
  pass file + case name into `torchrun_case` / `TorchCase`.
- For **in-process** ST that must use the framework: use a **thin** `test_*.py`
  (marks + `importlib` call only) and move heavy code to `_…_impl.py` so
  collecting the thin module does not load the framework.
- Name shared helpers **without** the `test_` prefix (e.g. `fully_shard_common.py`),
  so pytest does not collect them during suite discovery.

### Do not

- Import `tests.torch.utils` from a launcher —
  that module imports `torch` / `torch_npu`. It is **worker-only**.
- Import `hyper_parallel` or `torch` at module top of a
  `test_*.py` that only orchestrates `parallel_run` / `torchrun_case`.
- Mix launcher cases and heavy in-process assertions in the same `test_*.py`
  without splitting (launcher stays light; in-process goes to another module
  or `_…_impl.py`).
- Import case packages / backends at suite-planning time when AST metadata
  scan is enough (see `tests/shard_ops/framework` + `load_case_plan_from_package`).

### Quick check

After editing a launcher, importing the module in a clean interpreter must not
load `torch` or `hyper_parallel` into `sys.modules`.

## Patterns

- Mock distributed environments for unit tests — don't require actual multi-GPU setup
- Use `torchrun_case(file_name=..., case_name=..., master_port=..., num_proc=N)`
  from [distributed_launcher](../../tests/common/distributed_launcher.py). Omit `master_port` for automatic allocation.
- Prefer `parallel_run([TorchCase(...), ...])` when several
  cases share a device budget. See [parallel_case](../../tests/common/parallel_case.py)
- Gracefully skip tests when required hardware is unavailable
- Each test function should be self-contained — avoid shared mutable state between tests
