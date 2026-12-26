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
"""Production attention modules for CPU and accelerator precision checks."""

from types import SimpleNamespace

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention, GatedDeltaNet, KimiDeltaAttention
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MultiLatentAttentionModule,
)
from hyper_parallel.models.deepseek_v41.components.vision_attention import DeepseekV41VisionAttention
from tests.common.op_module_precision import ModulePrecisionCase
from tests.common.op_precision_inputs import Inputs
from tests.common.op_precision_sequence import _attention_values, _convolution, _delta_rule, _dense_attention


class _Packed(nn.Module):
    """Run two documents with a partial final chunk."""

    def __init__(self, layer: nn.Module, split: int, linear: bool = False) -> None:
        super().__init__()
        self.layer = layer
        self.split = split
        self.linear = linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass packed boundaries in the owning module's public format."""
        if self.linear:
            return self.layer(x, cu_seqlens=(0, self.split, x.shape[0]))
        return self.layer(x, actual_seq_len=(self.split, x.shape[1]))[0]


def _documents(module, x):
    """Keep projection GEMMs intact and evaluate token equations independently."""
    layer = module.layer
    if not module.linear:
        layer.attention_interface = _dense_attention
        return module(x)
    hidden, info, _ = layer.prepare_input(x, {"cu_seqlens": (0, module.split, len(x))})
    if hasattr(layer, "in_proj_qkv"):
        (mixed, beta, decay), gate = layer.project_inputs(hidden)
        mixed = _convolution(mixed, layer.conv1d.weight, layer.conv1d.bias, info)
        output = _delta_rule(*layer.prepare_core_inputs(mixed, beta, decay), info=info)
    else:
        projected = [_convolution(tensor, conv.weight, conv.bias, info)
                     for tensor, conv in zip(layer.project_inputs(hidden),
                                             (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d))]
        operands = layer.shape_inputs((*projected, *layer.project_state_gates(hidden)))
        output = _delta_rule(*operands, info=info, a_log=layer.A_log, dt_bias=layer.dt_bias,
                             lower_bound=layer.lower_bound)
        gate = layer.project_output_gate(hidden)
    return layer.project_output(output, gate).squeeze(0)


def _vision(module, x, cosine, sine):
    """The fixture uses identity rotation so the reference can project directly."""
    del cosine, sine
    tensors = [part.view(1, len(x), module.num_attention_heads, -1).transpose(1, 2)
               for part in module.wqkv(x).chunk(3, dim=-1)]
    return module.wo(_attention_values(*tensors).reshape_as(x))


def attention_module_cases(*, hardware: bool = False) -> list[ModulePrecisionCase]:
    """Build deterministic attention and linear-attention members with real projections.

    Args:
        hardware: Use accelerator dimensions and quantized BF16 inputs.
    """
    dtype = torch.bfloat16 if hardware else torch.float32
    inputs = Inputs(dtype)
    dim, hidden, split, length = (128, 128, 3, 68) if hardware else (4, 16, 2, 7)
    config = SimpleNamespace(
        hidden_size=hidden, num_attention_heads=2, num_key_value_heads=1, head_dim=dim,
        q_lora_rank=hidden, kv_lora_rank=hidden, qk_nope_head_dim=dim, qk_rope_head_dim=max(dim // 2, 4),
        v_head_dim=dim, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=dim, linear_value_head_dim=dim,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(184)
        vision = DeepseekV41VisionAttention(hidden, 2).to(dtype)
        cos = torch.ones(length, 1, hidden // 4)
        cases = [ModulePrecisionCase("vision", vision, _vision, (inputs.tensor(length, hidden), cos, cos * 0),
                                     (("attention", "vision"),), dtype)]
        for variant, layer in (("gqa", GroupedQueryAttentionModule), ("mla", MultiLatentAttentionModule)):
            member = _Packed(layer(config=config).to(dtype), split)
            cases.append(ModulePrecisionCase(variant, member, _documents, (inputs.tensor(1, length, hidden),),
                                             (("attention", variant),), dtype))
        chunk = 64 if hardware else 4
        for family, layer in (
            ("gdn", GatedDeltaNet(config=config, chunk_size=chunk)),
            ("kda", KimiDeltaAttention(hidden_size=hidden, num_heads=2, head_k_dim=dim,
                                       head_v_dim=dim, chunk_size=chunk)),
        ):
            # Keep decay gradients measurable even in the tiny CPU fixture.
            if family == "gdn" and not hardware:
                nn.init.zeros_(layer.A_log)
            member = _Packed(layer.to(dtype), split, linear=True)
            cases.append(ModulePrecisionCase(family, member, _documents, (inputs.tensor(length, hidden),),
                                             ((family, "zero_state"), ("causal_conv1d", "standard")), dtype))
    return cases


def packed_dsa_case(warmup: bool) -> ModulePrecisionCase:
    """Build a V3.2 layer with two causal documents and real teacher/student heads.

    Args:
        warmup: Use projected dense attention and dense teacher KL.
    """
    config = SimpleNamespace(
        hidden_size=128, num_attention_heads=32, q_lora_rank=128, kv_lora_rank=512,
        qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128, index_n_heads=32,
        index_head_dim=128, index_topk=1024, num_hidden_layers=1, dsa_loss_coeff=.3,
        rotary_interleaved=False, model_type="deepseek_v32", dsa_dense_warm_up=warmup,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(183)
        layer = DeepseekSparseAttention(config=config, layer_idx=0).to(torch.bfloat16)
    variants = (("attention", "mla_with_stats"), ("dsa_indexer_kl", "packed_dense_teacher")) if warmup else (
        ("dsa_indexer", "packed_causal_topk"), ("deepseek_sparse_attention", "absorbed_with_stats"),
        ("dsa_indexer_kl", "packed_sparse_teacher"),
    )
    inputs = Inputs(torch.bfloat16).tensor(1, 6, 128)
    return ModulePrecisionCase(f"dsa_warmup_{warmup}", _Packed(layer, 3), _documents, (inputs,), variants,
                               torch.bfloat16)
