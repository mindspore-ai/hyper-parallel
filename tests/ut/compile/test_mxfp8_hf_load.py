# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Hugging Face loads after graph weight lowering must update the live master."""

import operator
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import fx, nn

from hyper_parallel.compile import mxfp8
from hyper_parallel.components.checkpoint.huggingface_checkpointer import (
    HuggingFaceCheckpointer,
)
from hyper_parallel.core.distributed_checkpoint.metadata import (
    ChunkInfo,
    ChunkStorageMetadata,
)
from tests.ut.compile.test_mxfp8 import _dual_axis, _Experts, _payload


class TestGraphWeightHFLoad(unittest.TestCase):
    """Exercise real safetensors reads with CPU stand-ins for the NPU quantizer."""

    def test_load_after_lowering(self) -> None:
        """Both loaders must write through to the FP32 parameter used by the next graph replay."""
        for loader in ("legacy", "dcp"):
            with self.subTest(loader=loader):
                self._check_load(loader, sharded=False)

    def test_dcp_loads_only_local_shard(self) -> None:
        """The owner's chunk offset must still select the correct rows from a global tensor."""
        self._check_load("dcp", sharded=True)

    def _check_load(self, loader: str, *, sharded: bool) -> None:
        model = nn.Sequential(_Experts())
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        gm = fx.GraphModule(model, graph)
        with patch.object(model[0].grouped_linear.quantizer, "quantize_parameter", new=_payload), \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
            weights.lower(gm, model, ["0.weight"])
            master = model[0].weight
            version = master._version
            expected = torch.full_like(master, 5, dtype=torch.bfloat16)
            source = expected
            if sharded:
                source = torch.cat((torch.zeros_like(expected), expected))
                chunk = ChunkStorageMetadata(offsets=(expected.size(0), 0, 0), sizes=tuple(expected.shape))
                master.chunk_info = ChunkInfo(chunk, tuple(source.shape))
            with tempfile.TemporaryDirectory() as directory:
                save_file({"0.weight": source}, str(Path(directory) / "model.safetensors"))
                report = HuggingFaceCheckpointer(loader=loader, weights_mapping=[]).load(
                    directory, {"model": model},
                )["load_report"]
            self.assertEqual(report.loaded_keys, ("0.weight",))
            self.assertIs(model[0].weight, master)
            self.assertGreater(master._version, version)
            torch.testing.assert_close(master, expected.float(), rtol=0, atol=0)
            torch.testing.assert_close(model.state_dict(keep_vars=True)["0.weight"], expected, rtol=0, atol=0)
            weights.refresh()
            torch.testing.assert_close(gm(master), expected.to(torch.uint8))
