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


"""Lazy materialization contract for HF-native Llama causal language models."""
from typing import Any

from hyper_parallel.models.adapter_spec import ModelAdapterSpec, RecomputePolicy
from hyper_parallel.models.registry import register_model_adapter


def _register_materialization(model: Any) -> None:
    """Load the HF-specific buffer provider only when a Llama model is built."""
    # Preserve lazy family discovery without importing Transformers modeling code.
    from hyper_parallel.models.llama.adapter import materialization  # pylint: disable=C0415

    materialization.register_llama_materialization(model)


def _recompute_policy() -> RecomputePolicy:
    """Expose complete decoder regions only when a recipe selects their coverage."""
    return RecomputePolicy(region_patterns=("model.layers.*",), auto_apply_full=False)


def _loss_adapter() -> Any:
    """Load the optional no-full-logits loss provider only when selected."""
    # Defer registry-dependent forward rewriting during lazy family discovery.
    from hyper_parallel.models.llama.adapter import chunk_loss  # pylint: disable=C0415

    return chunk_loss


def _validation_spec() -> Any:
    """Keep optional validation dependencies outside normal model construction."""
    from hyper_parallel.models.llama.adapter.validation import model_validation_spec  # pylint: disable=C0415

    return model_validation_spec.get_validation_spec()


LLAMA_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="LlamaForCausalLM",
    model_type="llama",
    materialization=_register_materialization,
    recompute=_recompute_policy,
    loss=_loss_adapter,
    validation=_validation_spec,
)
register_model_adapter(LLAMA_ADAPTER_SPEC)
