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
"""Parameter-specific mixed precision and source identity on CPU."""

import unittest
import weakref
from itertools import product
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy


class TestMixedPrecisionCustomParams(unittest.TestCase):
    """Verify overrides through real parameter replacement, mocking only the mesh backend."""

    def setUp(self) -> None:
        """Isolate metadata-only meshes between tests."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    def _shard_model(self, model: nn.Module, policy: MixedPrecisionPolicy, comm_fusion: bool = False,
                     *, world_size: int = 2, **shard_options) -> None:
        """Apply FSDP on CPU without a process group or accelerator stream."""
        group = MagicMock(spec=torch.distributed.ProcessGroup)
        group.rank.return_value = 0
        group.size.return_value = world_size
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=group), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", list(range(world_size)), mesh_dim_names=("fsdp",), _init_backend=False)
            fully_shard(model, mesh=mesh, mp_policy=policy, comm_fusion=comm_fusion, **shard_options)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_pending_unshard_rejects_updates_before_writing(self, mock_gather):
        """Rank-local conversion and checkpoint writes can be retried after wait and reshard."""
        pending = MagicMock()

        def gather(output, local, *, async_op, group):
            output.copy_(local.repeat(group.size()))
            return pending if async_op else None

        mock_gather.side_effect = gather
        for zero_copy in (False, True):
            for update in ("load", "convert", "parent_assign"):
                with self.subTest(zero_copy=zero_copy, update=update):
                    mock_gather.reset_mock()
                    pending.reset_mock()
                    model = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
                    nn.init.zeros_(model.weight)
                    self._shard_model(model, MixedPrecisionPolicy(), True, comm_fusion_zero_copy=zero_copy)
                    handle = model.unshard(async_op=True)
                    dtype = torch.float32 if update == "convert" else torch.bfloat16
                    expected = torch.tensor([[1.0009765625, 2.001953125]], dtype=dtype)
                    parent = nn.Sequential(model)
                    checkpoint = DTensor.from_local(expected, model.weight.device_mesh, model.weight.placements)
                    with self.assertRaisesRegex(RuntimeError, "unshard is pending"):
                        if update == "convert":
                            model.float()
                        elif update == "parent_assign":
                            parent.load_state_dict({"0.weight": checkpoint}, assign=True)
                        else:
                            model.load_state_dict({"weight": expected})
                    pending.wait.assert_not_called()
                    handle.wait()
                    handle.wait()
                    pending.wait.assert_called_once_with()
                    mock_gather.assert_called_once()
                    torch.testing.assert_close(model.weight, torch.zeros(2, 2, dtype=torch.bfloat16))

                    model.reshard()
                    if update == "convert":
                        model.float()
                    if update == "parent_assign":
                        parent.load_state_dict({"0.weight": checkpoint}, assign=True)
                    else:
                        model.load_state_dict({"weight": expected})
                    model.unshard()
                    self.assertEqual(mock_gather.call_count, 2)
                    torch.testing.assert_close(model.weight, expected.repeat(2, 1), rtol=0, atol=0)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_assign_transposed_view_refreshes_gather_input(self, mock_gather):
        """A checkpoint can reuse the exact shard storage with a different logical layout."""
        def gather(output, local, *, group, **_):
            output.copy_(local.repeat(group.size()))

        mock_gather.side_effect = gather
        for zero_copy in (False, True):
            with self.subTest(zero_copy=zero_copy):
                model = nn.Linear(2, 4, bias=False)
                with torch.no_grad():
                    model.weight.copy_(torch.arange(8).reshape(4, 2))
                self._shard_model(model, MixedPrecisionPolicy(), True, comm_fusion_zero_copy=zero_copy)
                model.unshard()
                model.reshard()
                weight = model.weight
                view = DTensor.from_local(weight.to_local().T, weight.device_mesh, weight.placements)
                model.load_state_dict({"weight": view}, assign=True)
                model.unshard()
                expected = torch.tensor([[0., 2.], [1., 3.]]).repeat(2, 1)
                torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)

    def test_replica_cast_preserves_old_checkpoint_storage(self):
        """Rebinding a borrowed BF16 replica must preserve the original checkpoint through reshard."""
        model = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        nn.init.ones_(model.weight)
        self._shard_model(model, MixedPrecisionPolicy(param_dtype=torch.bfloat16), True, world_size=1)
        model.unshard()
        model.reshard()
        old = model.state_dict()["weight"]
        source = torch.full((2, 2), 3.015625)
        replacement = DTensor.from_local(source, old.device_mesh, old.placements)
        old_local = old.to_local()
        old_bytes = old_local.untyped_storage().nbytes()
        model.load_state_dict({"weight": replacement}, assign=True)
        for _ in range(2):
            model.unshard()
            torch.testing.assert_close(model.weight, source.bfloat16(), rtol=0, atol=0)
            model.reshard()
            self.assertEqual(old_local.untyped_storage().nbytes(), old_bytes)
            torch.testing.assert_close(old_local, torch.ones_like(old_local), rtol=0, atol=0)

    def test_cold_prefetch_across_independent_roots(self):
        """An independently wrapped target initializes its BF16 policy before the first prefetch."""
        first, second = (nn.Linear(2, 2, bias=False) for _ in range(2))
        for module in (first, second):
            with torch.no_grad():
                module.weight.copy_(torch.eye(2))
            self._shard_model(module, MixedPrecisionPolicy(param_dtype=torch.bfloat16), True, world_size=1)
        first.set_modules_to_forward_prefetch([second])
        x = torch.tensor([[1., 2.]])
        y = second(first(x))
        torch.testing.assert_close(y, x.bfloat16(), atol=0, rtol=0)
        y.sum().backward()
        torch.testing.assert_close(second.weight.grad.to_local(), x.expand(2, 2), atol=0, rtol=0)

    def test_rebinding_replica_between_forwards_preserves_gradients(self):
        """Both a live graph and a later forward contribute to the replacement shard."""
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(2))
        self._shard_model(model, MixedPrecisionPolicy(), True, world_size=1)
        x = torch.tensor([[1., 2.]], requires_grad=True)
        y = model(x)
        shard = model.weight
        new_local = 2 * torch.eye(2)
        new = DTensor.from_local(new_local, shard.device_mesh, shard.placements)
        model.load_state_dict({"weight": new}, assign=True)
        z = model(x * 3)
        (y + z).sum().backward()
        torch.testing.assert_close(model.weight.grad.to_local(), 4 * x.detach().expand(2, 2), atol=0, rtol=0)
        torch.testing.assert_close(x.grad, torch.full_like(x, 7), atol=0, rtol=0)

        model.unshard()
        squared = model.weight.square().sum()
        with torch.no_grad():
            model.hsdp_scheduler.hsdp_state.hsdp_params[0].sharded_param.to_local().add_(1)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            squared.backward()

    def test_rebinding_replica_after_mixed_precision_forward(self):
        """Saved views use the old weights and a compute-dtype change invalidates only the old backward."""
        for compute in (torch.bfloat16, None):
            with self.subTest(compute=compute):
                model = nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    model.weight.copy_(torch.eye(2))
                self._shard_model(model, MixedPrecisionPolicy(param_dtype=compute), True, world_size=1)
                x = torch.tensor([[1., 2.]], requires_grad=True)
                first = model(x)
                shard = model.weight
                new = DTensor.from_local(2 * torch.eye(2, dtype=torch.bfloat16), shard.device_mesh, shard.placements)
                model.load_state_dict({"weight": new}, assign=True)
                second = model((3 * x).bfloat16())
                if compute is None:
                    second.sum().backward()
                    torch.testing.assert_close(model.weight.grad.to_local(), 3 * x.detach().bfloat16().expand(2, 2))
                    with self.assertRaisesRegex(RuntimeError, "compute dtype changed"):
                        first.sum().backward()
                else:
                    (first + second).sum().backward()
                    torch.testing.assert_close(model.weight.grad.to_local(), 4 * x.detach().bfloat16().expand(2, 2))
                    torch.testing.assert_close(x.grad, torch.full_like(x, 7))

    def test_late_native_checkpoint_hook_guards_final_keys(self):
        """A native load may rename legacy keys or consume a key without touching the shard."""
        model = nn.Linear(2, 2, bias=False)
        parent = nn.Sequential(model)
        self._shard_model(model, MixedPrecisionPolicy(), True, world_size=1)
        before = model.weight.to_local().detach().clone()
        handle = model.unshard(async_op=True)

        def normalize(module, state_dict, prefix, *_args):
            del module
            if prefix + "legacy" in state_dict:
                state_dict[prefix + "weight"] = state_dict.pop(prefix + "legacy")
            else:
                state_dict.pop(prefix + "weight", None)

        replacement = DTensor.from_local(before + 1, model.weight.device_mesh, model.weight.placements)
        with model.register_load_state_dict_pre_hook(normalize):
            count = len(model._load_state_dict_pre_hooks)
            with self.assertRaisesRegex(RuntimeError, "is pending"):
                parent.load_state_dict({"0.legacy": replacement}, assign=True, strict=False)
            parent.load_state_dict({"0.weight": replacement}, assign=True, strict=False)
            self.assertEqual(len(model._load_state_dict_pre_hooks), count)
        handle.wait()
        torch.testing.assert_close(model.weight, before, atol=0, rtol=0)
        model.reshard()
        parent.load_state_dict({"0.weight": replacement}, assign=True)
        model.unshard()
        torch.testing.assert_close(model.weight, before + 1, atol=0, rtol=0)

    def test_manual_unshard_retries_meta_initialization(self):
        """Materializing after a failed unshard still applies the configured BF16 gather dtype."""
        for zero_copy, attempts in product((False, True), (1, 2)):
            with self.subTest(zero_copy=zero_copy, attempts=attempts):
                model = nn.Linear(2, 2, bias=False, device="meta", dtype=torch.float32)
                self._shard_model(model, MixedPrecisionPolicy(param_dtype=torch.bfloat16), True,
                                  world_size=1, comm_fusion_zero_copy=zero_copy)
                for _ in range(attempts):
                    with self.assertRaisesRegex(RuntimeError, "materialized from meta"):
                        model.unshard()
                model.to_empty(device="cpu")
                expected = torch.tensor([[1.002, 2.25], [3.5, 4.75]])
                model.load_state_dict({"weight": expected})
                model.unshard()
                torch.testing.assert_close(model.weight, expected.bfloat16(), rtol=0, atol=0)
                model.reshard()
                torch.testing.assert_close(model.weight.to_local(), expected, rtol=0, atol=0)

    def test_partial_load_skips_pending_sibling(self):
        """Native and HSDP parents can load only an idle sibling while another group is pending."""
        for sharded_root in (False, True):
            for assign in (False, True):
                with self.subTest(sharded_root=sharded_root, assign=assign):
                    parent = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
                    if assign or sharded_root:
                        self._shard_model(parent[0], MixedPrecisionPolicy(), True, world_size=1)
                    self._shard_model(parent[1], MixedPrecisionPolicy(), True, world_size=1)
                    if sharded_root:
                        self._shard_model(parent, MixedPrecisionPolicy(), True, world_size=1)
                    original = parent[1].weight.to_local().detach().clone()
                    handle = parent[1].unshard(async_op=True)
                    expected = torch.full((2, 2), 3.25)
                    value = expected
                    if assign:
                        weight = parent[0].weight
                        value = DTensor.from_local(expected, weight.device_mesh, weight.placements)
                    parent.load_state_dict({"0.weight": value}, strict=False, assign=assign)
                    updated = parent[0].weight
                    torch.testing.assert_close(updated.to_local() if isinstance(updated, DTensor) else updated,
                                               expected, rtol=0, atol=0)
                    self.assertTrue(parent[1].hsdp_scheduler.hsdp_state.param_group.unshard_pending)
                    handle.wait()
                    torch.testing.assert_close(parent[1].weight, original, rtol=0, atol=0)
                    parent[1].reshard()

    def test_native_partial_load_checks_tied_names_but_allows_buffers(self):
        """A pending group's shared alias is protected even when the owner also has buffers."""
        owner = nn.Linear(2, 2, bias=False)
        alias = nn.Module()
        alias.register_parameter("tied", owner.weight)
        alias.register_buffer("statistics", torch.zeros(1))
        child = nn.ModuleList([owner, alias])
        self._shard_model(child, MixedPrecisionPolicy(), True, world_size=1)
        parent = nn.ModuleList([child])
        original = owner.weight.to_local().detach().clone()
        handle = child.unshard(async_op=True)
        parent.load_state_dict({"0.1.statistics": torch.ones(1)}, strict=False)
        torch.testing.assert_close(alias.statistics, torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "unshard is pending"):
            parent.load_state_dict({"0.1.tied": torch.ones(2, 2)}, strict=False, assign=True)
        handle.wait()
        torch.testing.assert_close(owner.weight, original, rtol=0, atol=0)
        self.assertIs(alias.tied, owner.weight)
        child.reshard()

    def test_recursive_update_checks_pending_child_before_writing(self):
        """A replica-only pending child must also protect earlier siblings from a partial update."""
        parent = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
        self._shard_model(parent[1], MixedPrecisionPolicy(), True, world_size=1)
        self._shard_model(parent, MixedPrecisionPolicy(), True, world_size=1)
        checkpoint = {name: torch.ones_like(value.to_local()) for name, value in parent.state_dict().items()}
        before = parent[0].weight.to_local().detach().clone()
        handle = parent[1].unshard(async_op=True)
        with self.assertRaisesRegex(RuntimeError, "unshard is pending"):
            parent.load_state_dict(checkpoint)
        with self.assertRaisesRegex(RuntimeError, "unshard is pending"):
            parent.double()
        torch.testing.assert_close(parent[0].weight.to_local(), before, rtol=0, atol=0)
        handle.wait()
        parent[1].reshard()
        parent.load_state_dict(checkpoint)
        for name, weight in parent.state_dict().items():
            torch.testing.assert_close(weight.to_local(), checkpoint[name], rtol=0, atol=0)

    @patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor")
    def test_single_shard_refresh_with_and_without_other_buckets(self, mock_gather):
        """A changed replica refreshes its stable parameter even when the bucket plan is unchanged."""

        def gather(output, local, *, group, **_):
            output.copy_(local.repeat(group.size()))

        mock_gather.side_effect = gather
        for world_size in (1, 2):
            for zero_copy in (False, True):
                with self.subTest(world_size=world_size, zero_copy=zero_copy):
                    model = nn.Linear(2, 2, dtype=torch.bfloat16)
                    self._shard_model(model, MixedPrecisionPolicy(), True, world_size=world_size,
                                      comm_fusion_zero_copy=zero_copy, replicate_params={model.bias})
                    state = model.hsdp_scheduler.hsdp_state
                    state._init_mp_dtypes()
                    model.unshard()
                    model.reshard()
                    expected = torch.tensor([1.0009765625, 2.001953125])
                    param = next(p for p in state.hsdp_params if p.sharded_param is model.bias)
                    param.sharded_param._local_tensor = expected.clone()
                    param.reset_sharded_param()
                    model.unshard()
                    torch.testing.assert_close(model.bias, expected, rtol=0, atol=0)
                    self.assertEqual(model.weight.dtype, torch.bfloat16)

                    # A same-dtype replacement must rebind a replica's zero-copy local view as well.
                    model.reshard()
                    replacement = expected + 1
                    param.sharded_param._local_tensor = replacement
                    param.reset_sharded_param()
                    model.unshard()
                    self.assertEqual(model.bias.data_ptr(), replacement.data_ptr())
                    torch.testing.assert_close(model.bias, replacement, rtol=0, atol=0)

    def test_fields_override_policy_and_preserve_storage_dtype(self) -> None:
        """Feature: Per-field precision precedence.
        Description: Shard parameters with full, partial, absent, and explicit None overrides.
        Expectation: Compute and reduction use effective dtypes while unlisted parameters keep policy defaults.
        """
        cases = (
            (None, torch.bfloat16, torch.float32),
            ({}, torch.bfloat16, torch.float32),
            ({"param_dtype": torch.float32, "reduce_dtype": torch.float32}, torch.float32, torch.float32),
            ({"param_dtype": torch.float16}, torch.float16, torch.float32),
            ({"reduce_dtype": torch.float16}, torch.bfloat16, torch.float16),
            ({"param_dtype": None}, torch.float32, torch.float32),
            ({"reduce_dtype": None}, torch.bfloat16, torch.bfloat16),
            ({"param_dtype": None, "reduce_dtype": None}, torch.float32, torch.float32),
        )
        for custom_dtypes, compute_dtype, reduce_dtype in cases:
            with self.subTest(custom_dtypes=custom_dtypes):
                model = nn.Linear(4, 4)
                policy = MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    custom_params={model.weight: custom_dtypes} if custom_dtypes is not None else None,
                )

                self._shard_model(model, policy)
                state = model.hsdp_scheduler.hsdp_state
                state._init_mp_dtypes()  # pylint: disable=protected-access

                self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, compute_dtype)
                self.assertEqual(
                    state.hsdp_params[0].reduce_comm_dtype(torch.ones(4, dtype=compute_dtype)), reduce_dtype
                )
                self.assertEqual(model.weight.dtype, torch.float32)
                self.assertEqual(state.hsdp_params[1].all_gather_inputs[0].dtype, torch.bfloat16)
                self.assertEqual(state.hsdp_params[1].reduce_comm_dtype(), torch.float32)

    def test_original_parameter_and_storage_are_released(self) -> None:
        """Feature: Source parameter identity without storage retention.
        Description: Keep a policy and shared-weight FSDP module alive after sharding replaces its weight.
        Expectation: Original weight and storage expire; repeated dtype initialization retains the override.
        """
        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(8, 4))
        model.register_parameter("tied_weight", model.weight)
        parameter_ref = weakref.ref(model.weight)
        parameter_id = id(model.weight)
        storage_ref = StorageWeakRef(model.weight.untyped_storage())
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            custom_params={model.weight: {"param_dtype": torch.float32, "reduce_dtype": torch.float32}},
        )

        self._shard_model(model, policy)
        state = model.hsdp_scheduler.hsdp_state
        state._init_mp_dtypes()  # pylint: disable=protected-access
        state._init_mp_dtypes()  # pylint: disable=protected-access

        self.assertIsNone(parameter_ref())
        self.assertTrue(storage_ref.expired())
        self.assertEqual(policy.custom_params, {
            parameter_id: {"param_dtype": torch.float32, "reduce_dtype": torch.float32},
        })
        self.assertIs(model.weight, model.tied_weight)
        self.assertEqual(len(state.hsdp_params), 1)
        self.assertEqual(state.hsdp_params[0]._src_parameter_id, parameter_id)  # pylint: disable=protected-access
        self.assertFalse(hasattr(state.hsdp_params[0], "mp_policy"))
        self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, torch.float32)
        self.assertEqual(state.hsdp_params[0].reduce_comm_dtype(torch.ones(4)), torch.float32)

    def test_equal_valued_parameters_have_independent_overrides(self) -> None:
        """Feature: Parameter identity matching.
        Description: Configure different dtypes for two multi-element weights containing identical values.
        Expectation: Lookup preserves independent overrides without Tensor equality or value-based matching.
        """
        first = nn.Parameter(torch.ones(2, 3))
        second = nn.Parameter(torch.ones(2, 3))
        policy = MixedPrecisionPolicy(custom_params={
            first: {"param_dtype": torch.float32},
            second: {"param_dtype": torch.float16},
        })

        self.assertEqual(policy.custom_params[id(first)], {"param_dtype": torch.float32})
        self.assertEqual(policy.custom_params[id(second)], {"param_dtype": torch.float16})
        self.assertNotIn(id(nn.Parameter(torch.ones(2, 3))), policy.custom_params)

    def test_native_dtensor_parameter_uses_its_override(self) -> None:
        """Feature: Native DTensor precision overrides.
        Description: Apply FSDP to an original DTensor Parameter with an FP32 override.
        Expectation: Source metadata stays valid and ID-keyed overrides survive parameter replacement.
        """
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh(
                "cpu", torch.arange(4).reshape(2, 2), mesh_dim_names=("fsdp", "tp"), _init_backend=False
            )
            model = nn.Module()
            model.weight = nn.Parameter(DTensor.from_local(torch.ones(8, 4), mesh["tp"], (Replicate(),)))
            parameter_id = id(model.weight)
            policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                custom_params={model.weight: {"param_dtype": torch.float32, "reduce_dtype": torch.float32}},
            )

            fully_shard(model, mesh=mesh["fsdp"], mp_policy=policy)

        state = model.hsdp_scheduler.hsdp_state
        state._init_mp_dtypes()  # pylint: disable=protected-access

        self.assertIn(parameter_id, policy.custom_params)
        self.assertTrue(state.hsdp_params[0].source_shard_info.origin_is_dtensor)
        self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, torch.float32)
        self.assertEqual(state.hsdp_params[0].reduce_comm_dtype(torch.ones(4)), torch.float32)

    def test_override_values_are_copied(self) -> None:
        """Feature: Policy configuration ownership.
        Description: Modify the input dtype dictionary after creating a policy.
        Expectation: The normalized policy retains its original dtype values.
        """
        parameter = nn.Parameter(torch.ones(4))
        custom_dtypes = {"param_dtype": torch.float32}
        policy = MixedPrecisionPolicy(custom_params={parameter: custom_dtypes})

        custom_dtypes["param_dtype"] = torch.float16

        self.assertEqual(policy.custom_params[id(parameter)], {"param_dtype": torch.float32})

    def test_fused_communication_uses_overridden_dtypes(self) -> None:
        """Feature: Mixed-dtype communication fusion.
        Description: Unshard FP32 and BF16 parameters and bucket direct and accumulated gradients.
        Expectation: All-gather and reduce-scatter use their independently overridden dtypes.
        """
        model = nn.Linear(4, 4)
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            custom_params={model.weight: {"param_dtype": torch.float32, "reduce_dtype": torch.bfloat16}},
        )

        self._shard_model(model, policy, comm_fusion=True)
        state = model.hsdp_scheduler.hsdp_state
        state._init_mp_dtypes()  # pylint: disable=protected-access

        def _fake_all_gather(output, input_tensor, **kwargs):
            output.copy_(input_tensor.repeat(kwargs["group"].size()))

        def _fake_reduce_scatter(**kwargs):
            output = kwargs["output"]
            output.copy_(kwargs["input"].view(kwargs["group"].size(), -1).sum(dim=0))
            return MagicMock()

        with patch("hyper_parallel.core.fully_shard.param_group.dist.all_gather_into_tensor",
                   side_effect=_fake_all_gather) as mock_all_gather:
            state.param_group.unshard()
            state.param_group.wait_for_unshard()

        self.assertEqual([bucket.dtype for bucket in state.param_group.all_gather_buckets],
                         [torch.float32, torch.bfloat16])
        self.assertEqual([call.args[1].dtype for call in mock_all_gather.call_args_list],
                         [torch.float32, torch.bfloat16])
        self.assertEqual([call.args[0].dtype for call in mock_all_gather.call_args_list],
                         [torch.float32, torch.bfloat16])
        self.assertIs(state.param_group.all_gather_buckets[0].hsdp_params[0], state.hsdp_params[0])
        self.assertIs(state.param_group.all_gather_buckets[1].hsdp_params[0], state.hsdp_params[1])

        for accumulated in (False, True):
            with self.subTest(accumulated=accumulated):
                for hsdp_param in state.hsdp_params:
                    hsdp_param.unsharded_accumulated_grad = None
                    hsdp_param.unsharded_param.grad = torch.ones_like(hsdp_param.unsharded_param)
                    if accumulated:
                        hsdp_param.to_accumulated_grad_if_needed()
                with patch("hyper_parallel.core.fully_shard.param_group.dist.reduce_scatter_tensor",
                           side_effect=_fake_reduce_scatter) as mock_reduce_scatter:
                    state.param_group.foreach_reducescatter(torch.distributed.ReduceOp.SUM)

                reduce_buckets = state.param_group.reduce_scatter_buckets
                self.assertEqual([bucket.dtype for bucket in reduce_buckets], [torch.bfloat16, torch.float32])
                self.assertEqual([call.kwargs["input"].dtype for call in mock_reduce_scatter.call_args_list],
                                 [torch.bfloat16, torch.float32])
                self.assertIs(reduce_buckets[0].hsdp_params[0], state.hsdp_params[0])
                self.assertIs(reduce_buckets[1].hsdp_params[0], state.hsdp_params[1])
                state.param_group.wait_reduce_scatter_and_issue_all_reduce()
                for hsdp_param in state.hsdp_params:
                    reduced_grad = hsdp_param.reduce_scatter_output()
                    torch.testing.assert_close(reduced_grad, torch.full_like(reduced_grad, 2))
                    hsdp_param.clear_reduce_scatter_output()
                state.param_group.reset_iter_state()

    def test_invalid_custom_params_fail_at_policy_construction(self) -> None:
        """Feature: Core precision configuration validation.
        Description: Supply FQN keys, tuple values, unknown fields, and non-Torch dtypes.
        Expectation: Policy construction raises ValueError before any parameter is sharded.
        """
        parameter = nn.Parameter(torch.ones(4))
        for custom_params in (
            [],
            {"weight": {"param_dtype": torch.float32}},
            {torch.ones(4): {"param_dtype": torch.float32}},
            {parameter: (torch.float32, torch.float32)},
            {parameter: {"output_dtype": torch.float32}},
            {parameter: {"param_dtype": "float32"}},
        ):
            with self.subTest(custom_params=custom_params), self.assertRaisesRegex(ValueError, "custom_params"):
                MixedPrecisionPolicy(custom_params=custom_params)

    def test_fp32_override_keeps_original_low_precision_storage(self) -> None:
        """Feature: Separate compute and storage precision.
        Description: Shard a BF16 weight with an FP32 compute and reduction override.
        Expectation: All-gather inputs and reduction use FP32 while sharded storage remains BF16.
        """
        model = nn.Linear(4, 4, dtype=torch.bfloat16)
        policy = MixedPrecisionPolicy(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            custom_params={model.weight: {"param_dtype": torch.float32, "reduce_dtype": torch.float32}},
        )

        self._shard_model(model, policy)
        state = model.hsdp_scheduler.hsdp_state
        state._init_mp_dtypes()  # pylint: disable=protected-access

        self.assertEqual(model.weight.dtype, torch.bfloat16)
        self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, torch.float32)
        self.assertEqual(state.hsdp_params[0].reduce_comm_dtype(torch.ones(4)), torch.float32)

    def test_override_survives_meta_materialization(self) -> None:
        """Feature: Deferred precision initialization.
        Description: Materialize an FP32 meta weight as BF16 after the original Parameter is released.
        Expectation: Lazy dtype initialization resolves the FP32 override using the source parameter ID.
        """
        model = nn.Module()
        model.weight = nn.Parameter(torch.empty(8, 4, device="meta", dtype=torch.float32))
        parameter_ref = weakref.ref(model.weight)
        parameter_id = id(model.weight)
        policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            custom_params={model.weight: {"param_dtype": torch.float32, "reduce_dtype": torch.float32}},
        )
        self._shard_model(model, policy)
        state = model.hsdp_scheduler.hsdp_state
        self.assertIsNone(parameter_ref())
        self.assertIn(parameter_id, policy.custom_params)

        model.weight = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
        state.lazy_init()
        state.lazy_init()

        self.assertEqual(model.weight.dtype, torch.bfloat16)
        self.assertFalse(hasattr(state.hsdp_params[0], "mp_policy"))
        self.assertEqual(state.hsdp_params[0].param_dtype, torch.float32)
        self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, torch.float32)
        self.assertEqual(state.hsdp_params[0].reduce_comm_dtype(torch.ones(4)), torch.float32)
