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
"""FSDP local shard copies restore Host module state without replacing parameters."""

from collections import OrderedDict
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.core.fully_shard.utils import load_into_param
from tests.common.engram_family import mock_vp_group


class _Root(HSDPModule, nn.Module):
    """Exercise the FSDP API without starting distributed workers."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        HSDPModule.__init__(self)


class _Layer(nn.Module):
    """Record loading even when a module owns a sharded parameter."""

    def __init__(self, parameter: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(parameter)
        self.loaded = []

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.loaded.append((prefix, dict(local_metadata)))
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class _ExtraStateLayer(_Layer):
    """Persist module semantics alongside a sharded weight."""

    def __init__(self, parameter: torch.Tensor) -> None:
        super().__init__(parameter)
        self.asset = "current"

    def get_extra_state(self) -> str:
        """Return the asset identity."""
        return self.asset

    def set_extra_state(self, state: str) -> None:
        """Restore the asset identity."""
        self.asset = state


class _ShardLayer(_Layer):
    """Own DTensor restoration through an overridden module load interface."""

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self.loaded.append(prefix)
        source = state_dict[prefix + "weight"]
        if isinstance(source, DTensor):
            source = source.to_local()
        self.weight.to_local().copy_(source)


class TestFSDPLoadStateDict(unittest.TestCase):
    """Keep existing shard-copy behavior while restoring module state."""

    def setUp(self):
        self.mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("dp",), _init_backend=False)


    def _tensor(self, value=0.0, dtype=torch.float32):
        return DTensor.from_local(torch.full((2, 2), value, dtype=dtype), self.mesh, [Shard(0)])

    def _host_model(self):
        """Build a sharded model with a dense parameter and a Host owner table."""
        model = _Root()
        model.dense = nn.Parameter(self._tensor())
        table = HostEngramTable(
            source_weight=nn.Parameter(torch.empty((16, 2), device="meta")), logical_rows=15,
        )
        table.weight = nn.Parameter(torch.empty((8, 2), device="meta"))
        table.bind_planned_shard(vp_rank=1, vp_size=2, vp_group=mock_vp_group(2, 1))
        torch.utils.swap_tensors(table.weight, nn.Parameter(torch.full((8, 2), -3.0)))
        table.assets_digest = "assets"
        model.embed = table
        return model

    def test_host_load_checks_assets_zeros_padding_and_preserves_references(self):
        """Restore copied or DCP in-place owner views through the Host load interface."""
        for in_place in (False, True):
            with self.subTest(in_place=in_place):
                model = self._host_model()
                table = model.embed
                parameter = table.weight
                dense = model.dense
                state = model.state_dict()
                if not in_place:
                    state["embed.weight"] = state["embed.weight"].clone()
                state["embed.weight"].fill_(7)
                table.append_rows(torch.tensor([0]), torch.ones((1, 2)))
                with patch.object(table, "set_extra_state", wraps=table.set_extra_state) as validate:
                    model.load_state_dict(state)
                validate.assert_called_once_with({"assets_digest": "assets"})
                self.assertIs(table.weight, parameter)
                self.assertIs(model.dense, dense)
                torch.testing.assert_close(parameter[:7], torch.full((7, 2), 7.0))
                torch.testing.assert_close(parameter[7:], torch.zeros((1, 2)))
                self.assertFalse(table.pending_chunks)
                self.assertEqual(tuple(state["embed.weight"].shape), (7, 2))

    def test_host_rejects_asset_mismatch_missing_extra_state_and_assign(self):
        """Keep asset validation and Host parameter-reference protection in the simple loader."""
        model = self._host_model()
        state = model.state_dict()
        state["embed._extra_state"] = {"assets_digest": "wrong"}
        with self.assertRaisesRegex(ValueError, "asset digest mismatch"):
            model.load_state_dict(state)
        state["embed._extra_state"] = {"assets_digest": "assets"}
        with self.assertRaisesRegex(ValueError, "assign=False"):
            model.load_state_dict(state, assign=True)
        del state["embed._extra_state"]
        with self.assertRaisesRegex(RuntimeError, "Missing key.*embed._extra_state"):
            model.load_state_dict(state)

    def test_plain_module_load_receives_metadata_and_restores_extra_state(self):
        """Invoke custom non-DTensor module loading without changing the shard-copy path."""
        model = _Root()
        model.child = _ExtraStateLayer(torch.zeros((2, 2)))
        state = OrderedDict({"child.weight": torch.full((2, 2), 7.0), "child._extra_state": "saved"})
        state._metadata = {"child": {"version": 17}}
        model.load_state_dict(state)
        self.assertEqual(model.child.asset, "saved")
        self.assertEqual(model.child.loaded, [("child.", {"version": 17, "assign_to_params_buffers": False})])
        torch.testing.assert_close(model.child.weight, torch.full((2, 2), 7.0))

    def test_overridden_dtensor_loader_owns_its_weight_and_descendants_use_generic_copy(self):
        """Honor overridden loaders regardless of tensor type without skipping descendant weights."""
        for source in (self._tensor(7.0), torch.full((2, 2), 7.0)):
            with self.subTest(source_type=type(source).__name__):
                model = _Root()
                model.child = _ShardLayer(self._tensor())
                model.child.proj = nn.Linear(2, 2, bias=False)
                state = {"child.weight": source, "child.proj.weight": torch.full((2, 2), 3.0)}
                with patch("hyper_parallel.core.fully_shard.api.load_into_param", wraps=load_into_param) as copy:
                    model.load_state_dict(state)
                self.assertEqual(model.child.loaded, ["child."])
                torch.testing.assert_close(model.child.weight.to_local(), torch.full((2, 2), 7.0))
                torch.testing.assert_close(model.child.proj.weight, torch.full((2, 2), 3.0))
                self.assertEqual(copy.call_count, 1)
                self.assertIs(copy.call_args.args[0], model.child.proj.weight)


    def test_dtensor_and_local_inputs_preserve_parameters_and_cast_dtype(self):
        """Preserve parameter identities while loading DTensor and local inputs."""
        for source in (self._tensor(3.0), torch.full((2, 2), 3.0, dtype=torch.float64)):
            with self.subTest(source_type=type(source).__name__):
                model = _Root()
                model.weight = nn.Parameter(self._tensor())
                parameter = model.weight
                model.load_state_dict({"weight": source})
                self.assertIs(model.weight, parameter)
                self.assertEqual(parameter.dtype, torch.float32)
                self.assertTrue(parameter.requires_grad)
                torch.testing.assert_close(parameter.to_local(), torch.full((2, 2), 3.0))


    def test_global_input_is_distributed_before_module_copy(self):
        model = _Root()
        model.weight = nn.Parameter(self._tensor())
        source = torch.arange(8).float().reshape(4, 2)
        with patch("hyper_parallel.core.fully_shard.api.distribute_tensor",
                   return_value=self._tensor(9.0)) as distribute:
            model.load_state_dict({"weight": source})
        self.assertIs(distribute.call_args.args[0], source)
        torch.testing.assert_close(model.weight.to_local(), torch.full((2, 2), 9.0))


    def test_meta_local_shard_is_materialized_without_replacing_parameter(self):
        model = _Root()
        model.weight = nn.Parameter(self._tensor())
        parameter = model.weight
        parameter._local_tensor = torch.empty((2, 2), device="meta", requires_grad=True)
        model.load_state_dict({"weight": torch.full((2, 2), 4.0)})
        self.assertIs(model.weight, parameter)
        self.assertTrue(parameter.requires_grad)
        self.assertFalse(parameter.to_local().is_meta)
        torch.testing.assert_close(parameter.to_local(), torch.full((2, 2), 4.0))


    def test_tensor_extension_loads_fp32_update_weights(self):
        """Restore FP32 update weights through the tensor-extension load path."""
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                model = _Root()
                value = self._tensor(dtype=torch.bfloat16) if sharded else torch.zeros((2, 2), dtype=torch.bfloat16)
                model.weight = nn.Parameter(value)
                local = model.weight.to_local() if sharded else model.weight
                local._hp_fsdp_extension = True
                main = self._tensor() if sharded else torch.zeros((2, 2))
                model.weight.main_param = nn.Parameter(main)
                source = torch.full((2, 2), 1.234567)
                model.load_state_dict({"weight": source})
                main_local = (model.weight.main_param.to_local() if sharded else model.weight.main_param)
                torch.testing.assert_close(main_local, source, rtol=0, atol=0)
                torch.testing.assert_close(local, torch.zeros((2, 2), dtype=torch.bfloat16))
                with self.assertRaisesRegex(ValueError, "tensor extensions"):
                    model.load_state_dict({"weight": source}, assign=True)


    def test_assign_preserves_existing_dtensor_only_and_plain_input_behavior(self):
        """Preserve existing assign behavior for DTensor and plain tensor inputs."""
        model = _Root()
        model.weight = nn.Parameter(self._tensor())
        previous = model.weight
        model.load_state_dict({"weight": torch.ones((2, 2))}, assign=True)
        self.assertIs(model.weight, previous)
        source = self._tensor(8.0)
        model.load_state_dict({"weight": source}, assign=True)
        self.assertIsNot(model.weight, previous)
        self.assertIsInstance(model.weight, DTensor)
        self.assertTrue(model.weight.requires_grad)
        torch.testing.assert_close(model.weight.to_local(), torch.full((2, 2), 8.0))
