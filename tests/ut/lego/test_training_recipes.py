# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise the distributed layout and optimizer window of the shipped LEGO recipes."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.training_demo.lego.benchmark import TimedTrainer, _sweep_order
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.data.batching.build_dataloader import calculate_num_micro_batches
from hyper_parallel.distributed.mesh import ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.lego.lego_schedule import compile_plan
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.trainer.config.parser import load_training_config

_MODELS = Path(__file__).resolve().parents[3] / "hyper_parallel" / "models"


@pytest.mark.parametrize("name", [
    "qwen3_5", "qwen3_5_moe", "qwen3_6_moe", "qwen3_8", "qwen3_omni", "qwen3_vl_moe",
    "qwen4_exp", "qwen4_moe_exp", "glm5_next", "kimi_k3", "kimi_k26", "deepseek_v41",
])
def test_lego_training_recipe(name):
    """Check the actual YAML before loading any weights or initializing a process group."""
    recipe, = (_MODELS / name).glob("recipe*/train_lego.yaml")
    config = load_training_config(recipe)
    assert config.training.manual_gc and config.training.gc_steps > 0
    spec = ParallelTopologySpec.from_config(config)
    world_size = {"deepseek_v41": 16, "kimi_k26": 512}.get(name, 8)
    if name == "kimi_k26":
        with pytest.raises(ValueError):
            resolve_parallel_layout(spec, 8)
    layout = resolve_parallel_layout(spec, world_size)
    trainer = config.training
    count = calculate_num_micro_batches(trainer.global_batch_size, trainer.micro_batch_size, layout.dp_size)
    assert trainer.micro_batch_size == 1 and count >= 2
    parallel = config.accelerator
    assert parallel.pp_size == 1
    encoder = parallel.encoder_parallel
    assert encoder.enabled and encoder.vision_enabled
    domain = parallel.cp_size * parallel.tp_size
    assert domain > 1 and domain % encoder.vision.encoder_cp_size == 0
    if name in {"qwen3_vl_moe", "qwen4_moe_exp", "kimi_k26"}:
        assert encoder.vision.encoder_cp_size == parallel.cp_size == 1
        assert not parallel.sequence_parallel
    stages = ["vision"]
    if name == "qwen3_omni":
        assert encoder.audio.enabled and domain % encoder.audio.encoder_cp_size == 0
        stages.append("audio")
    adapter = LegoAdapter(tuple(LegoStage(stage, lambda *_: None) for stage in stages),
                          lambda *_: None, supports_encoder_parallel=True)
    plan = compile_plan(adapter, config.lego, count)
    assert sum(op.kind == "decode" for op in plan.operations) == count
    for stage in stages:
        group = config.lego.group_size[stage]
        assert 1 < group <= count
        for kind in ("forward", "backward"):
            operations = [op for op in plan.operations if op.stage == stage and op.kind == kind]
            assert len(operations) == (count + group - 1) // group
            assert sorted(index for op in operations for index in op.indices) == list(range(count))


def test_kimi_k26_encoder_parameter_ownership():
    """Encoder Parallel already declares TP replication for each complete encoder subtree."""
    config = load_training_config(_MODELS / "kimi_k26/recipes/train_lego.yaml")
    encoder_paths = get_model_adapter("kimi_k26").encoder_parallel().isolated_subtrees
    assert set(encoder_paths) == {"model.vision_tower", "model.mm_projector"}
    for override in config.plan_overrides:
        if not override.params:
            continue
        matches = [override.match] if isinstance(override.match, str) else override.match
        for name in matches:
            assert not any(name.startswith(path + ".") for path in encoder_paths), name


def test_vision_sweep_balances_samples_and_keeps_audio():
    """Select the quickest candidate from balanced blocks without changing any audio grouping."""
    trainer = object.__new__(TimedTrainer)
    trainer.warmup = 2
    trainer.base = SimpleNamespace(num_micro_batches=4, config=SimpleNamespace(training=SimpleNamespace(max_steps=10)))
    trainer.candidates = {}
    initial = LegoConfig("grouped_encoder", {"vision": 2, "audio": 4})
    trainer.lego_runtime = SimpleNamespace(config=initial, plan=lambda count: None)
    trainer.sweep_vision([2, 4])
    assert trainer.lego_runtime.config is initial
    assert trainer.order == [2, 4, 2, 4, 4, 2, 4, 2, 2, 4]
    assert trainer.candidates[4].group_size == {"vision": 4, "audio": 4}
    trainer.durations = [0.1 if width == 4 else 0.2 for width in trainer.order[2:]]
    trainer.peaks = {2: 3., 4: 5.}
    assert trainer.sweep_results()[0] == {"vision": 4, "mean_ms": 100., "median_ms": 100., "peak_allocated_gib": 5.}


@pytest.mark.parametrize("widths,warmup,steps", [([1, 1], 2, 10), ([1, 0], 2, 10), ([1, 2], 1, 9), ([1, 2], 2, 9)])
def test_vision_sweep_rejects_invalid_or_uneven_trials(widths, warmup, steps):
    """Every group must have both warm-up and a balanced number of measured samples."""
    with pytest.raises(ValueError):
        _sweep_order(widths, warmup, steps)


def test_qwen4_moe_training_plan():
    """Preflight the nested model factory, routed experts and TP replicas on a CPU mesh."""
    pytest.importorskip("transformers.models.qwen4_moe")

    import torch

    from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, init_device_mesh
    from hyper_parallel.distributed._builder.planner import ShardingPlanner
    from hyper_parallel.models.module_build import build_module_context, construct_family_model, prepare_model_components
    from hyper_parallel.models.qwen4_moe_exp.adapter.registration import get_model_factory
    from hyper_parallel.models.registry import get_model_adapter
    from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
    from tests.ut.lego.test_multimodal import _qwen4_moe

    config = load_training_config(_MODELS / "qwen4_moe_exp/recipes/train_lego.yaml")
    setup = SimpleNamespace(mesh_context=config.accelerator)
    normalize_distributed_setup_overrides(setup, config)
    original, _ = _qwen4_moe()
    context = build_module_context(setup, device=torch.device("cpu"), dtype=torch.float32,
                                   model_spec=get_model_adapter("qwen4_moe"), config=original.config)
    model = construct_family_model(get_model_factory(), original.config, context=context)
    model, _ = prepare_model_components(model, context)
    try:
        mesh = init_device_mesh("cpu", (4, 1, 2), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=tuple(range(8)), init_backend=False)
        plan = ShardingPlanner().plan(model, mesh, tp_size=2, cp_size=1, ep_size=2)
        layer = "model.language_model.layers.0"
        assert plan.modules[f"{layer}.linear_attn"].params["in_proj_qkv.weight"] == {}
        assert plan.modules[f"{layer}.mlp.experts"].params["gate_up_proj"]["ep"].dim == 0
        assert plan.modules["lm_head"].params["weight"]["tp"].dim == 0
    finally:
        _DEVICE_MESH_MAP.clear()
