```text
tests/torch/shard/ops/
├── test_shard_ops_suite.py      # pytest entry for all Torch cases
├── cases/                       # one file per operator
│   ├── __init__.py              # auto-discovers case_*.py
│   ├── case_sort.py
│   └── case_cat.py
└── framework/                   # Torch-specific backend
    ├── __init__.py
    └── backend_torch.py
```
```python
import torch
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from tests.shard_ops.framework import (
    CompareSpec, InputSpec, OpShardCase, register,
)

def _sort_dp(x):
    return torch.sort(x, dim=-1)

register(OpShardCase(
    name="sort_ops_2d_dp",
    fn=_sort_dp,
    inputs=[InputSpec(shape=(8, 16), init="randn", seed=42)],
    placements=[(Shard(0), Replicate())],
    compare=CompareSpec.equal(),
    tags=("cpu_level0", "npu_level0"),
))
```
```python
# 4-D tensor on a 2-D mesh (dp, tp): length-2 tuple (one per mesh axis)
mesh_shape=(2, 2)
placements=[(Shard(0), Shard(1))]   # dp axis shards tensor dim 0; tp axis shards tensor dim 1

# 2-D tensor on a 1-D mesh (tp): length-1 tuple
mesh_shape=(2,)
placements=[(Shard(1),)]            # tp axis shards tensor dim 1 (the k dim)
```
```python
_GROUPS_CPU_LEVEL0 = build_suite_groups(
    cases_pkg=CASES_PKG,
    tag_include={"cpu_level0"}, fail_fast=True,
)
```
```bash
# Torch (CPU default)
python -m tests.shard_ops.framework --case sort_ops_2d_dp --num-proc 4
python -m tests.shard_ops.framework --device-type npu --case sort_ops_2d_dp --num-proc 4
```
```bash
HYPER_PARALLEL_SHARD_CASE_FILTER="sort_ops_*" \
  pytest tests/torch/shard/ops/test_shard_ops_suite.py::test_shard_ops_cpu_level0 -vs
```
```python
tags=("cpu_level0", "npu_level0")   # runs level0 on both
tags=("cpu_level0", "npu_level1")   # level0 on CPU, level1 on NPU
tags=("npu_level0",)                # NPU only
```