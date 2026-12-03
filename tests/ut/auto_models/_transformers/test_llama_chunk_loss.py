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


"""Compare the Llama loss adapter against an independent native HF objective."""
import copy

import pytest
import torch
from torch.nn import functional
from transformers import LlamaConfig, LlamaForCausalLM

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMLoss
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
@pytest.mark.parametrize("all_masked", [False, True])
def test_native_logits_and_chunk_gradients(all_masked: bool) -> None:
    """Feature: llama chunk loss.
    Description: Native logits and chunk gradients.
    Expectation: Binding preserves inference and every parameter, mask and gradient."""
    torch.manual_seed(42)
    config = LlamaConfig.from_dict(
        {
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "tie_word_embeddings": True,
            "attention_dropout": 0.0,
        }
    )
    config._attn_implementation = "sdpa"
    native = LlamaForCausalLM(config)
    model = copy.deepcopy(native)
    identities = {name: id(value) for name, value in model.named_parameters()}
    loss_fn = ChunkedCausalLMLoss(chunk_size=3)
    loss_fn.bind_model(model)
    loss_fn.bind_model(model)
    assert {name: id(value) for name, value in model.named_parameters()} == identities
    assert model.lm_head.weight is model.model.embed_tokens.weight
    inputs = torch.randint(0, 32, (2, 7))
    targets = torch.randint(0, 32, (2, 7))
    mask = torch.ones_like(targets, dtype=torch.bool)
    mask[:, -1] = False
    if all_masked:
        mask.zero_()
    logits = native(input_ids=inputs, use_cache=False).logits
    assert torch.equal(logits, model(input_ids=inputs, use_cache=False).logits)
    effective = targets.masked_fill(~mask, -100)
    reference = functional.cross_entropy(
        logits.float().reshape(-1, 32), effective.reshape(-1), reduction="sum"
    ) / mask.sum().clamp_min(1)
    prepared = loss_fn.prepare_model_inputs({"input_ids": inputs}, {"shift_labels": targets, "loss_mask": mask})
    output = model(**prepared, use_cache=False)
    assert output.logits is None
    actual = loss_fn(model_output=output, labels=None)
    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    actual.backward()
    reference.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, dict(native.named_parameters())[name].grad, rtol=1e-5, atol=1e-7)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
def test_chunk_adapter_rejects_unsupported_cache() -> None:
    """Feature: llama chunk loss.
    Description: Chunk adapter rejects unsupported cache.
    Expectation: Training-only chunk loss rejects generation cache before decoder execution."""
    config = LlamaConfig.from_dict(
        {
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        }
    )
    model = LlamaForCausalLM(config)
    loss_fn = ChunkedCausalLMLoss(chunk_size=3)
    loss_fn.bind_model(model)
    with pytest.raises(ValueError, match="KV cache"):
        model(
            input_ids=torch.zeros((1, 3), dtype=torch.long),
            chunk_loss_targets=torch.zeros((1, 3), dtype=torch.long),
            chunk_loss_mask=None,
            chunk_loss_chunk_size=3,
            chunk_loss_ignore_index=-100,
            use_cache=True,
        )
