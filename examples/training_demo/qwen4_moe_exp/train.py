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
"""Run a tiny Qwen4-MoE training step or load a local text checkpoint."""

import argparse
import math

import torch
import transformers

from hyper_parallel.components.ops import ops
from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model


def _tiny_config():
    return transformers.AutoConfig.for_model(
        "qwen4_moe_text",
        vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=24, layer_types=["linear_attention", "indexed_attention"],
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        hc_count=2, hc_lowrank=8, ple_layer_ids=[1], ple_embed_dim=16, heads_per_ngram=2,
        ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
        indexer_n_heads=2, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 1]},
        eos_token_id=127, use_cache=False, architectures=["Qwen4MoeForCausalLM"],
    )


def main() -> None:
    """Train on one fixed synthetic batch and optionally save the resulting model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local HF Qwen4-MoE text checkpoint")
    parser.add_argument("--output", help="Directory for save_pretrained")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    # Tiny head dimensions and dilated PLE convolution need the native HP implementations.
    ops.set_backends({"causal_conv1d": "native", "gdn": "native", "rope": "native"})
    torch.manual_seed(42)
    if args.checkpoint:
        config = transformers.AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
        if config.model_type != "qwen4_moe_text":
            parser.error("--checkpoint requires a qwen4_moe_text checkpoint")
        model = HyperAutoModelForCausalLM.from_pretrained(
            args.checkpoint, model_factory=build_model, attn_implementation="eager",
        )
    else:
        model = HyperAutoModelForCausalLM.from_config(
            _tiny_config(), model_factory=build_model, attn_implementation="eager",
        )
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    tokens = torch.randint(model.config.vocab_size, (1, 16), device=model.device)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
        loss.backward()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite loss at step {step + 1}")
        optimizer.step()
        print(f"step={step + 1} device={model.device} loss={value:.6f}")
    if args.output:
        model.save_pretrained(args.output)


if __name__ == "__main__":
    main()
