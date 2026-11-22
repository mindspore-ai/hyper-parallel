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
"""Preserve model-owned validation while sharing the Host Engram lifecycle."""

import unittest
from types import SimpleNamespace

import torch

from hyper_parallel.components.modules.engram.host_engram import HostEngramModule
from hyper_parallel.components.modules.engram.host_state import HostEngramState
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import MODEL_SPEC
from hyper_parallel.components.modules.engram import Engram
from hyper_parallel.models.external_state import ExternalBuildContext


def _model() -> torch.nn.Module:
    """Construct the device Engram family with tiny hash assets."""
    config = SimpleNamespace(engram_storage_backend="device", hidden_size=4, hc_mult=2, rms_norm_eps=1e-6)
    assets = {
        "layer_ids": [0], "max_ngram_size": 2, "num_heads": 2,
        "token_map": list(range(6)), "pad_token_id": 0,
        "primes": [[[5, 7]]], "multipliers": [[1, 3]],
        "num_embeddings": [12], "padded_num_embeddings": [16], "head_dim": 2,
    }
    with torch.device("meta"):
        model = torch.nn.Module()
        model.config = config
        model.engram = Engram(config=SimpleNamespace(
            hidden_size=4, hc_mult=2, eps=1e-6, clamp_value=1e-6, layer_id=0,
            assets=assets, embedding_dim=2, padded_num_embeddings=16,
        ))
    return model


class TestHostState(unittest.TestCase):
    """Exercise external state through the registered Engram provider."""

    def setUp(self) -> None:
        """Use the production meta build policy without process groups."""
        self.context = ExternalBuildContext(None, {}, torch.device("meta"), torch.float32, False)

    def test_host_module_uses_shared_state_and_preserves_alias(self) -> None:
        """A fully replaced model builds the state class used by recovery code."""
        model = _model()
        model.config.engram_storage_backend = "host"
        model.engram = HostEngramModule(module=model.engram)
        state = MODEL_SPEC.external_state(model, self.context)
        self.assertIsInstance(state, HostEngramState)
        self.assertIs(state.tables["engram.embed"], model.engram.embed)

    def test_device_backend_keeps_native_module(self) -> None:
        """Device-only construction continues without external Host ownership."""
        self.assertIsNone(MODEL_SPEC.external_state(_model(), self.context))
