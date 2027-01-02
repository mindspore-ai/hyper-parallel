# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Check stage-specific FSDP communication against an unsharded full-model backward."""

import os
from copy import deepcopy
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # pylint: disable=unused-import
from torch import nn

from hyper_parallel import init_device_mesh
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.stage_roots import wrap_stage_roots


class _Sensor(nn.Module):
    """Each root owns its first linear and wraps the second as a child unit."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="sensor_stage_test")
        self.encoder = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.decoder = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.marker = nn.Parameter(torch.randn(8))

    def forward(self, rows, *, encode=False):
        return self.encoder(rows) if encode else self.decoder(rows) + self.marker


def _bind(model):
    def encode(batches, _sources):
        features = model(torch.cat([batch["rows"] for batch in batches]), encode=True)
        return [{"rows": part} for part in features.chunk(len(batches))]

    stage = LegoStage("sensor", encode, module_paths=("encoder",))
    return LegoAdapter((stage,), lambda _batch, features: features["sensor"])


def _compare(mesh, device, frozen, fused):
    torch.manual_seed(12)
    reference = _Sensor().to(device)
    if frozen:
        reference.get_submodule(frozen).requires_grad_(False)
    if frozen == "decoder":
        reference.marker.requires_grad_(False)
    model = deepcopy(reference)
    model._hp_model_adapter_spec = ModelAdapterSpec(
        architecture="Sensor", model_type=model.config.model_type, lego=_bind,
        lego_decoder_params=("marker",),
        fsdp_plan=lambda _: [FSDPUnitSpec("encoder.1", "block"), FSDPUnitSpec("decoder.1", "block")],
    )
    context = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=dist.get_world_size())
    manager = FSDP2Manager(FSDP2Config(comm_fusion=fused), context)
    assert wrap_stage_roots(model, manager)
    runtime = LegoRuntime.from_model(model, LegoConfig("interleaved_1f1b", {"sensor": 2}))
    encoder = runtime.adapter.stages[0].forward
    decoder = runtime.adapter.decoder_forward
    for root in (encoder, decoder):
        root.set_reduce_op_type("sum")
    assert set(reference.state_dict()) == set(model.state_dict())

    def decode(_index, features):
        loss = decoder(features["sensor"]["rows"]).square().sum()
        loss.backward()
        return loss.detach()

    for _ in range(2):
        batches = [{"rows": torch.randn(2, 8, device=device) + dist.get_rank()} for _ in range(4)]
        for batch in batches:
            reference(reference(batch["rows"], encode=True)).square().sum().backward()
        runtime.run_window(batches, decode)
        assert encoder.hsdp_scheduler.scheduler_ctx is not decoder.hsdp_scheduler.scheduler_ctx
        for root, child in ((encoder, model.encoder[1]), (decoder, model.decoder[1])):
            assert child.hsdp_scheduler.scheduler_ctx is root.hsdp_scheduler.scheduler_ctx
            assert (child.hsdp_scheduler.hsdp_state.param_group is not None) == fused
        for name, param in reference.named_parameters():
            grad = model.get_parameter(name).grad
            if not param.requires_grad:
                assert grad is None, name
                continue
            dist.all_reduce(param.grad)
            torch.testing.assert_close(grad.full_tensor(), param.grad, rtol=1e-4, atol=1e-5, msg=name)
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)


def test_stage_gradients():
    """Check two encoder groups per update, heterogeneous inputs, frozen stages and fused children."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        mesh = init_device_mesh("npu", (dist.get_world_size(),), mesh_dim_names=("fsdp_shard",))
        for frozen in (None, "encoder", "decoder"):
            for fused in (False, True):
                _compare(mesh, device, frozen, fused)
    finally:
        dist.destroy_process_group()
