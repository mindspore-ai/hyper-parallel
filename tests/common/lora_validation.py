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
"""Small scratch Qwen3-MoE fixtures for adapter interface validation."""

from copy import deepcopy
from unittest.mock import patch

import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from hyper_parallel.models._transformers.auto_model import HyperAutoModelForCausalLM


LORA_CONFIG = {"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "r": 4, "lora_alpha": 4}


def build_pair(device: str = "cpu", activation_checkpoint=None, distributed_setup=None) -> tuple:
    """Construct Hyper and upstream PEFT models with identical starting tensors.

    Args:
        device: Explicit CPU or accelerator device for the test.
        activation_checkpoint: Optional native Hyper recomputation configuration.
        distributed_setup: Optional native topology and FSDP construction settings.

    Returns:
        Hyper candidate and upstream PEFT reference.
    """
    # Optional dependency is required only for selected LoRA validation cases.
    from peft import LoraConfig, get_peft_model  # pylint: disable=C0415

    config = Qwen3MoeConfig.from_dict({
        "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
        "moe_intermediate_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "num_experts": 4, "num_experts_per_tok": 2, "max_position_embeddings": 128,
        "attention_dropout": 0.0, "use_cache": False,
    })
    with patch("hyper_parallel.models._transformers.auto_model._current_device",
               return_value=torch.device(device)):
        candidate = HyperAutoModelForCausalLM.from_config(
            config, peft_config=LORA_CONFIG, attn_implementation="eager",
            torch_dtype=torch.float32, model_init_dtype="float32",
            activation_checkpoint=activation_checkpoint, distributed_setup=distributed_setup)
    reference = get_peft_model(Qwen3MoeForCausalLM(deepcopy(candidate.config)),
                               LoraConfig(**LORA_CONFIG)).to(device)
    # Gather a tiny test base as well as A/B so the reference starts from the exact
    # tensors produced by a meta -> layout -> FSDP -> initialization build.
    weights = {name: value.full_tensor() if hasattr(value, "full_tensor") else value
               for name, value in candidate.state_dict().items()}
    reference.base_model.model.load_state_dict(weights, strict=True)
    return candidate, reference


def token_batch(step: int, batch_size: int = 4) -> torch.Tensor:
    """Create replayable global token IDs without external tokenizer or assets.

    Args:
        step: Global step identifying a deterministic input batch.
        batch_size: Global sample count.

    Returns:
        CPU token tensor; causal label shifting remains model-owned.
    """
    generator = torch.Generator(device="cpu").manual_seed(701 + step)
    return torch.randint(3, 128, (batch_size, 16), generator=generator)
