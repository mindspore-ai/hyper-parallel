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
"""Check K3 FSDP call boundaries, pipeline ownership and differentiable history."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel import EncoderParallelConfig, build_encoder_parallel_runtime
from hyper_parallel.distributed.fsdp_plan import prefetch_links
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.kimi_k3.kimi_k3_spec import MODEL_SPEC
from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration
from hyper_parallel.models.pipeline import PipelineConfig, partition_model


def test_k3_fsdp_plan_matches_training_calls(k3_config):
    """Every prefetched unit must run its hooks, including the training-time QB router."""
    model = KimiK3ForConditionalGeneration(k3_config)
    plan = MODEL_SPEC.fsdp_plan(model)
    assert [unit.role for unit in plan] == [
        "embedding", "patch_embed", "encoder_block", "mm_projector", "attention", "dense_mlp",
        "attention", "router", "experts", "shared_experts", "head",
    ]
    assert {unit.fqn for unit in plan if unit.comm_fusion} == {
        "vision_tower.patch_embed", "vision_tower.encoder.blocks.0",
    }
    calls = []
    for unit in plan:
        model.get_submodule(unit.fqn).register_forward_pre_hook(lambda _m, _args, name=unit.fqn: calls.append(name))
    ids = torch.tensor([[1, 31, 2, 3]])
    model(input_ids=ids)
    assert calls == [unit.fqn for unit in plan if unit.fqn.startswith("language_model.")]
    links = prefetch_links(plan, forward_depth=1, backward_depth=1)
    for name in calls:
        forward, backward = links[name]
        assert set(forward + backward) <= set(calls)
    calls.clear()
    model(input_ids=ids, pixel_values=torch.randn(4, 3, 2, 2), image_grid_thw=torch.tensor([[1, 2, 2]]),
          image_feature_indices=torch.tensor([-1, 0, -1, -1]))
    assert calls == [unit.fqn for unit in plan]


@pytest.mark.parametrize("points", [[2], [1, 3]])
def test_k3_pipeline_history_and_endpoints(k3_config, points):
    """Compare every active parameter across cuts inside and between residual blocks."""
    torch.manual_seed(912)
    k3_config.text_config.num_hidden_layers = 4
    k3_config.text_config.is_kda_layer = lambda i: i % 2 == 0
    original = KimiK3ForConditionalGeneration(k3_config)
    ids = torch.arange(8).reshape(2, 4)
    decoder = original.language_model.model
    hidden = decoder.embed_tokens(ids)
    history = hidden.new_zeros(*ids.shape, 0, hidden.shape[-1])
    for layer in decoder.layers:
        hidden, history = layer(hidden, block_residual=history)
    blocks = torch.cat((history, hidden.unsqueeze(2)), dim=2).flatten(0, 1)
    residual = decoder.output_attn_res
    # Exercise nonuniform block weights and their gradients across stage boundaries.
    with torch.no_grad():
        residual.projection.uniform_(-0.1, 0.1)
    keys = blocks * torch.rsqrt(blocks.square().mean(-1, keepdim=True) + residual.eps)
    scores = (keys * (residual.norm_weight * residual.projection.squeeze(0))).sum(-1)
    combined = torch.matmul(scores.softmax(-1).unsqueeze(1), blocks).view_as(hidden)
    expected = original.language_model.lm_head(decoder.norm(combined))
    expected.square().sum().backward()
    inputs, stages = (), []
    for rank in range(len(points) + 1):
        stage = deepcopy(original)
        stage.zero_grad(set_to_none=True)
        stages.append(stage)
        mesh = SimpleNamespace(pp_rank=rank, pp_size=len(points) + 1)
        partition_model(stage, mesh, PipelineConfig(split_points=points))
        local = stage.language_model.model
        assert (local.embed_tokens is not None) == (rank == 0)
        assert (local.output_attn_res is not None) == (rank == len(points))
        assert (stage.language_model.lm_head is not None) == (rank == len(points))
        inputs = local(input_ids=ids if not rank else None, pipeline_inputs=inputs)
        if rank < len(points):
            assert len(inputs) == 2 and all(t.requires_grad for t in inputs)
            assert inputs[1].shape == (ids.numel(), (points[rank] + 1) // 2, hidden.shape[-1])
    staged = [unit for stage in stages for unit in MODEL_SPEC.fsdp_plan(stage)]
    assert not any(unit.comm_fusion for unit in staged)
    assert [unit.fqn for unit in staged] == [unit.fqn for unit in MODEL_SPEC.fsdp_plan(original)]
    actual = stages[-1].language_model.lm_head(inputs.last_hidden_state)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    parameters = [(name, param) for stage in stages for name, param in stage.named_parameters()]
    assert len(parameters) == len(dict(original.named_parameters()))
    assert dict(parameters).keys() == dict(original.named_parameters()).keys()
    for name, param in parameters:
        torch.testing.assert_close(param.grad, original.get_parameter(name).grad)


def test_k3_pipeline_rejects_missing_history(k3_config):
    """A boundary with just the prefix cannot reproduce the source backward."""
    model = KimiK3ForConditionalGeneration(k3_config)
    partition_model(model, SimpleNamespace(pp_rank=1, pp_size=2))
    with pytest.raises(ValueError, match="requires 2 activation tensors"):
        model.language_model.model(pipeline_inputs=(torch.randn(1, 4, 4),))


@pytest.mark.parametrize("schedule", ["interleaved_1f1b", "mpipe"])
def test_interleaved_ownership(k3_config, schedule):
    """Check uneven chunks, MTP placement and one vision owner under each schedule."""
    k3_config.text_config.num_hidden_layers = 5
    k3_config.text_config.num_nextn_predict_layers = 1
    full = KimiK3ForConditionalGeneration(k3_config)
    config = PipelineConfig(schedule=schedule, split_points=[1, 3, 4])
    mesh = init_device_mesh("cpu", (1, 1, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=(0,), init_backend=False)
    keys = []
    for rank, layers in enumerate((["0", "3"], ["1", "2", "4"])):
        context = MeshContext(pp_rank=rank, pp_size=2, device_mesh=mesh)
        parts = deepcopy(full), deepcopy(full)
        for index, part in enumerate(parts):
            partition_model(part, context, config, index)
            assert part.language_model.model.carry_mtp_embeddings
        tower = parts[0].vision_tower
        if schedule == "mpipe":
            units = tuple(unit.fqn + "." for unit in MODEL_SPEC.fsdp_plan(parts[0]))
            assert all(f"vision_tower.{name}".startswith(units) for name, _ in tower.named_parameters())

        model = MODEL_SPEC.pipeline_parallel().combine_chunks(parts, None).eval()
        keys.extend(model.state_dict())
        assert list(model.language_model.model.layers) == layers
        assert (model.language_model.model.embed_tokens is not None) == (rank == 0)
        assert (model.language_model.mtp is not None) == (rank == 1)
        assert all(not part.training for part in parts)
        runtime = build_encoder_parallel_runtime(
            config=EncoderParallelConfig(enabled=True), mesh_context=context, model=model,
            model_adapter_spec=MODEL_SPEC, execution_options={},
        )
        assert (runtime is not None) == (rank == 0 or schedule == "mpipe")
        if runtime is not None:
            assert runtime.bridge.tower is tower
        if schedule == "mpipe":
            visual = runtime.model
            owned = set(model.parameters())
            assert all((p in owned) == (rank == 0) for p in visual.parameters())
            text = {"input_ids": torch.ones(1, 4, dtype=torch.long)}
            visual.prepare_mpipe_step([text], context)
            assert not visual.mpipe_active
            visual.prepare_mpipe_step([{"image_grid_thw": torch.tensor([[1, 2, 2]])}, text], context)
            assert visual.mpipe_active
    assert sorted(keys) == sorted(full.state_dict())
