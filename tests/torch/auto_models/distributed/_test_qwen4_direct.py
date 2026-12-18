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
"""Two-rank direct Qwen4 CP/EP numerical acceptance worker."""

import os
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
)
from hyper_parallel.trainer.config.parallelism import (
    normalize_distributed_setup_overrides,
)
from hyper_parallel.trainer.config.parser import load_training_config


def _config() -> Qwen4ExpConfig:
    config = Qwen4ExpConfig.from_json_file("tests/ut/auto_models/models/qwen4_exp/tiny_config.json")
    config.hp_mtp_loss_weight = 0.1
    config.text_config.dtype = config.vision_config.dtype = "float32"
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    return config


def _setup(cp: int, ep: int, device: str, *, dense: bool = False) -> DistributedSetup:
    world = dist.get_world_size()
    mesh = MeshContext(dp_size=world // cp, cp_size=cp, ep_size=ep, dp_shard_size=world, edp_shard_size=world // ep)
    if not dense:
        mesh.build_meshs(device, world)
    setup = DistributedSetup() if dense else DistributedSetup(mesh_context=mesh)
    recipe = load_training_config(Path("hyper_parallel/models/qwen4_exp/recipe/qwen4_exp.yaml"))
    normalize_distributed_setup_overrides(setup, recipe)
    return setup


def _copy_weights(reference, model, ep: int, device: str) -> None:
    """Copy the reference state into each local parameter shard."""
    reference_state = reference.state_dict()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            value = reference_state[name].to(device)
            if isinstance(parameter, DTensor):
                value = distribute_tensor(value, parameter.device_mesh, parameter.placements)
            elif parameter.shape != value.shape and ".experts." in name:
                value = value.chunk(ep, dim=0)[dist.get_rank() % ep]
            parameter.copy_(value)
        for name, buffer in model.named_buffers():
            if name in reference_state:
                buffer.copy_(reference_state[name])


def _assert_gradients(model, reference, ep: int) -> None:
    """Compare reconstructed distributed gradients with the dense reference."""
    for name, parameter in model.named_parameters():
        expected_grad = reference.get_parameter(name).grad
        if expected_grad is None:
            if parameter.grad is not None:
                raise AssertionError(f"unexpected gradient: {name}")
            continue
        if parameter.grad is None:
            raise AssertionError(f"missing gradient: {name}")
        gradient = parameter.grad
        # Sum contributions across sequence/data ranks; expert full_tensor gathers disjoint owners first.
        if isinstance(gradient, DTensor):
            gradient = gradient.full_tensor()
        elif gradient.shape != expected_grad.shape and ".experts." in name:
            shards = [torch.empty_like(gradient) for _ in range(ep)]
            dist.all_gather(shards, gradient)
            gradient = torch.cat(shards, dim=0)
        gradient = gradient.detach().clone()
        if ".experts." not in name or ep == 1:
            dist.all_reduce(gradient)
        gradient /= dist.get_world_size()
        torch.testing.assert_close(
            gradient, expected_grad, atol=4e-5, rtol=5e-4, msg=lambda msg, key=name: f"{key} {msg}"
        )


def _check(cp: int, ep: int, device: str, *, include_vision: bool = True) -> None:
    torch.manual_seed(42)
    config = _config()
    reference = HyperAutoModelForImageTextToText.from_config(
        deepcopy(config), model_factory=Qwen4ExpForConditionalGeneration, model_init_dtype="float32",
        attn_implementation="sdpa", distributed_setup=_setup(1, 1, device, dense=True),
    ).to(device)
    model = HyperAutoModelForImageTextToText.from_config(
        deepcopy(config),
        model_init_dtype="float32",
        attn_implementation="sdpa",
        distributed_setup=_setup(cp, ep, device),
    )
    layer = model.model.language_model.layers[0]
    if cp > 1 and layer.linear_attn.cp_context.size != cp:
        raise AssertionError("Missing GDN sequence partition")
    expert = layer.mlp.experts.gate_up_proj
    local_expert = expert.to_local() if isinstance(expert, DTensor) else expert
    if local_expert.shape[0] != config.text_config.num_experts // ep:
        raise AssertionError("Expected EP-local expert parameters")
    _copy_weights(reference, model, ep, device)
    ids = torch.tensor([[10, 502, 500, 503, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]], device=device)
    mask = torch.ones_like(ids)
    mask[:, 0] = 0
    labels = ids.clone()
    labels[:, :4] = -100
    inputs = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": mask,
        "use_cache": False,
        "pixel_values": torch.linspace(0, 1, 6144, device=device).reshape(4, -1),
        "image_grid_thw": torch.tensor([[1, 2, 2]], device=device),
        "mm_token_type_ids": ids.eq(500).int(),
        "output_router_logits": True,
        "output_hidden_states": True,
    }
    if not include_vision:
        for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            inputs.pop(key)
    expected = reference(**inputs)
    actual = model(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(actual.loss, expected.loss, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(actual.aux_loss, expected.aux_loss, atol=3e-5, rtol=3e-4)
    for first, second in zip(actual.hidden_states, expected.hidden_states, strict=True):
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-4)
    expected.loss.backward()
    actual.loss.backward()
    _assert_gradients(model, reference, ep)
    if dist.get_rank() == 0:
        print(
            f"PASS direct Qwen4 CP={cp} EP={ep} vision={include_vision}: outputs and all parameter gradients",
            flush=True,
        )


def test_qwen4_direct_cpu() -> None:
    """Feature: Compare direct CP2, EP2 and combined execution with the same dense weights.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        for cp, ep in ((2, 1), (1, 2), (2, 2)):
            _check(cp, ep, "cpu")
            _check(cp, ep, "cpu", include_vision=False)
    finally:
        dist.destroy_process_group()


def test_qwen4_direct_npu() -> None:
    """Feature: Run the same numerical contracts with actual NPU grouped kernels and HCCL.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    dist.init_process_group("hccl")
    try:
        for cp, ep in ((2, 1), (1, 2), (2, 2)):
            _check(cp, ep, "npu")
    finally:
        dist.destroy_process_group()


def test_qwen4_direct_npu_text() -> None:
    """Feature: Validate text CP/EP independently of the optional vision backend.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    dist.init_process_group("hccl")
    try:
        for cp, ep in ((2, 1), (1, 2), (2, 2)):
            _check(cp, ep, "npu", include_vision=False)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if os.environ.get("QWEN4_TEST_DEVICE") == "npu":
        test_qwen4_direct_npu()
    else:
        test_qwen4_direct_cpu()
