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
"""Two-NPU CP and FSDP initialization using the public AutoModel entry point."""

from datetime import timedelta
import os

import torch
import torch.distributed as dist
from transformers import Qwen3_5MoeForCausalLM as HFMoeForCausalLM

from hyper_parallel.components.modules import GatedDeltaNet, GroupedExperts
from hyper_parallel.core.dtensor.random import manual_seed
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.replacement import ModuleReplacementRequest
from tests.common.qwen35_initialization import poison_storage, text_config


def test_qwen35_initialization_npu() -> None:
    """Exercise actual sharded GDN state and HF parent-owned router initialization."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        # Exercise both native families and stock HF MoE with and without replacements.
        for moe, cp, use_hf in ((False, 2, False), (True, 2, False), (True, 2, True), (True, 1, True)):
            mesh = MeshContext(dp_size=2 // cp, cp_size=cp, dp_shard_size=2, sequence_parallel=False)
            mesh.build_meshs("npu", dist.get_world_size())
            config = text_config(moe)
            config.num_hidden_layers = 1
            config.layer_types = ["linear_attention"]
            replacements = (
                ModuleReplacementRequest(match=("*.linear_attn",), target=GatedDeltaNet,
                                         kwargs={"ulysses_degree": None}),
                ModuleReplacementRequest(match=("*.mlp.experts",), target=GroupedExperts),
            ) if use_hf and cp == 2 else ()
            layer = "Qwen3_5MoeDecoderLayer" if moe else "Qwen35DecoderLayer"
            setup = DistributedSetup(mesh_context=mesh, module_replacement_requests=replacements,
                                     strategy_config=FSDP2Config(dp_shard_size=2, wrapper_class=[layer]))
            manual_seed(211, mesh.device_mesh)
            with poison_storage():
                model = HyperAutoModelForCausalLM.from_config(
                    config, torch_dtype=torch.float32, attn_implementation="eager", distributed_setup=setup,
                    model_factory=HFMoeForCausalLM if use_hf else None,
                )
            assert isinstance(model, HFMoeForCausalLM) == use_hf, type(model)
            for name, parameter in model.named_parameters():
                shard = parameter.to_local()
                assert torch.isfinite(shard).all(), f"Uninitialized parameter {name}"
            block = model.model.layers[0]
            gdn = block.linear_attn
            if cp == 2:
                assert gdn.cp_size == 2, f"Expected CP2, got {gdn.cp_size}"
            heads = gdn.A_log.to_local()
            assert heads.numel() == 2, f"Expected two local heads, got {heads.numel()}"
            torch.testing.assert_close(gdn.dt_bias.to_local(), torch.ones_like(heads))
            offset = model.model.norm.weight.to_local()
            torch.testing.assert_close(offset, torch.zeros_like(offset))
            weights = [gdn.in_proj_qkv.weight]
            if moe:
                weights.extend([block.mlp.experts.gate_up_proj, block.mlp.experts.down_proj])
            for weight in weights:
                actual = weight.to_local().detach().std().item()
                assert abs(actual - config.initializer_range) < 0.001, f"Unexpected projection std {actual}"
    finally:
        dist.destroy_process_group()
