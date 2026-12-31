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
"""Serve the HyperParallel Qwen3 decoder with vLLM scheduling and paged attention."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix

from hyper_parallel.components.checkpoint.load_groups import shard_for_target
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import AttentionBackend


def _paged_attention(module: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                     attention_mask: None, **kwargs) -> tuple[torch.Tensor, None]:
    """Map HP's [1, heads, tokens, dim] to vLLM rows and restore the output projection layout."""
    del attention_mask, kwargs
    rows = [tensor.transpose(1, 2).squeeze(0).flatten(1) for tensor in (query, key, value)]
    output = module.paged_attention(*rows)
    return output.reshape(1, query.size(2), module.num_heads, module.v_head_dim), None


class HPQwen3ForCausalLM(nn.Module):
    """Serve HP Qwen3 with vLLM scheduling and checkpoint-format weight updates.

    Subclasses can select a vLLM attention backend or customize the HP build
    while keeping the same decoder, scheduler and weight-loading interfaces.
    """

    attention_backend: type[AttentionBackend] | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        """Build the HP decoder and bind each local GQA layer to the vLLM KV cache."""
        super().__init__()
        # HP checks parameter version counters during materialization, even in an inference worker.
        with torch.inference_mode(False), torch.no_grad():
            hp_model = self._build_model(vllm_config)
        self.config = hp_model.config
        self.model = hp_model.model
        self.lm_head = hp_model.lm_head
        self._pending_weights: set[str] | None = None

        for index, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            # HP's sharding plan has already localized both head counts.
            attn.paged_attention = Attention(
                num_heads=attn.num_heads,
                num_kv_heads=attn.num_key_value_heads,
                head_size=attn.qk_head_dim,
                head_size_v=attn.v_head_dim,
                attn_backend=self.attention_backend,
                scale=attn.scaling,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=attn.sliding_window,
                prefix=maybe_prefix(prefix, f"model.layers.{index}.self_attn.paged_attention"),
            )
            attn.attention_interface = _paged_attention

    @staticmethod
    def _build_model(config: VllmConfig) -> Qwen3ForCausalLM:
        """Apply the training model's sharding plan on the worker's existing TP group."""
        model_config = config.model_config
        if config.quant_config is not None:
            raise ValueError("HPQwen3ForCausalLM requires unquantized weights")
        if model_config.head_dtype != model_config.dtype:
            raise ValueError("HP Qwen3 uses the model dtype for its LM head")
        hf_config = deepcopy(model_config.hf_config)
        # vLLM temporarily unties redundant checkpoint keys, but only re-ties its own
        # ParallelLMHead. Preserve HP's training layout and verify both copies on load.
        if model_config.word_embeddings_untied_by_checkpoint:
            hf_config.tie_word_embeddings = True

        group = get_tp_group()
        mesh = DeviceMesh.from_group(
            group.device_group, config.device_config.device_type, mesh_dim_names=("tp",),
        )
        context = MeshContext(device_mesh=mesh, tp_size=group.world_size, tp_rank=group.rank_in_group)
        return HyperAutoModelForCausalLM.from_config(
            hf_config,
            model_factory=Qwen3ForCausalLM,
            distributed_setup=DistributedSetup(mesh_context=context),
            torch_dtype=model_config.dtype,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed scheduled tokens with the HP vocabulary shard."""
        return self.model.embed_tokens(input_ids.unsqueeze(0)).squeeze(0)

    def forward(
        self, input_ids: torch.Tensor | None, positions: torch.Tensor,
        intermediate_tensors: None = None, inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one scheduled prefill or decode step and preserve vLLM token order."""
        del intermediate_tensors
        # vLLM supplies request boundaries and KV slots through its forward context.
        # A single causal mask over these packed rows would mix unrelated requests.
        output = self.model(
            input_ids=input_ids.unsqueeze(0) if input_ids is not None else None,
            inputs_embeds=inputs_embeds.unsqueeze(0) if inputs_embeds is not None else None,
            position_ids=positions.unsqueeze(0),
            attention_mask={"full_attention": None, "sliding_attention": None},
            use_cache=False,
            return_dict=True,
        )
        return output.last_hidden_state.squeeze(0)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project only the rows selected by vLLM before it computes sampling probabilities."""
        return self.lm_head(hidden_states.unsqueeze(0)).squeeze(0)

    def _parameter_name(self, name: str) -> str:
        """Map the two tied checkpoint names to the embedding, including during meta reloads."""
        if name == "lm_head.weight" and self.config.tie_word_embeddings:
            return "model.embed_tokens.weight"
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Copy HF tensors into the same HP shards for startup and subsequent updates."""
        loaded = set()
        for name, weight in weights:
            if name.endswith(".rotary_emb.inv_freq"):
                continue
            name = self._parameter_name(name)
            target = self.get_parameter(name)
            shard = shard_for_target(name, weight, target)
            duplicate = name in loaded if self._pending_weights is None else name not in self._pending_weights
            if duplicate:
                if not torch.equal(target, shard.to(target)):
                    raise ValueError(f"Conflicting checkpoint tensors for {name}")
            else:
                # vLLM wraps the parameter loader during layerwise weight transfers.
                loader = getattr(target, "weight_loader", default_weight_loader)
                loader(target, shard)
            loaded.add(name)
            if self._pending_weights is not None:
                self._pending_weights.discard(name)
        return loaded

    def begin_weight_update(self) -> None:
        """Start or restart a full refresh while generation is paused.

        Buckets are applied in place. After an interrupted transfer, start again
        from the first bucket and keep generation paused until the update succeeds.
        """
        self._pending_weights = {self._parameter_name(name) for name, _ in self.named_parameters()}

    def finish_weight_update(self) -> None:
        """Check completeness before the caller resets cached prefixes and resumes serving."""
        if self._pending_weights is None:
            raise RuntimeError("No HP weight update is in progress")
        if self._pending_weights:
            raise ValueError(f"Incomplete HP weight update, missing {sorted(self._pending_weights)}")
        self._pending_weights = None
