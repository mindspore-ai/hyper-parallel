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
"""Unit tests for fully_shard list support (no NPU required).

Covers _get_root_modules, _validate_module_for_fully_shard, and fully_shard(list) API:
root filtering, validation, in-place return, scheduler backfill. Platform/mesh mocked; no NPU.
"""
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch, MagicMock

# Force torch platform before any hyper_parallel imports

# pylint: disable=C0413
import torch
from torch import nn

from hyper_parallel.core.fully_shard.api import (
    _extend_module_with_hsdp_interface,
    _check_hsdp_input_valid,
    HsdpValidationOptions,
    _get_root_modules,
    _get_device_from_mesh,
    _normalize_replicate_params,
    _resolve_local_tensor,
    _validate_managed_params_source_shard_infos,
    _validate_module_for_fully_shard,
    fully_shard,
    HSDPModule,
    get_model_state_dict,
    hsdp_sync_stream,
)
from hyper_parallel.core.fully_shard.hsdp_scheduler import HSDPSchedulerContext, HSDPSchedulerV2
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy, SourceShardMetaInfo
from hyper_parallel.core.dtensor.placement_types import Replicate


def _default_mp_policy():
    """Create default MixedPrecisionPolicy for tests."""
    return MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        output_dtype=torch.float32,
    )


class SimpleLinear(nn.Module):
    """Simple linear module for testing."""

    def __init__(self, in_features=4, out_features=4):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return x @ self.weight + self.bias


class ParentModule(nn.Module):
    """Parent module containing child modules."""

    def __init__(self):
        super().__init__()
        self.child = SimpleLinear(4, 4)

    def forward(self, x):
        return self.child(x)


class TestGetRootModules(unittest.TestCase):
    """Unit tests for _get_root_modules (root vs child in a module list)."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.device = torch.device("cpu")

    def test_sibling_modules_both_roots(self):
        """Two sibling modules (neither contains the other) are both roots.

        description: _get_root_modules([linear1, linear2]) with no parent-child relation.
        expectation: len(roots)==2, both linear1 and linear2 in roots.
        feature: fully_shard _get_root_modules siblings.
        """
        # Arrange
        linear1 = SimpleLinear(4, 4)
        linear2 = SimpleLinear(4, 4)
        # Act
        roots = _get_root_modules([linear1, linear2])
        # Assert
        self.assertEqual(len(roots), 2)
        self.assertIn(linear1, roots)
        self.assertIn(linear2, roots)

    def test_parent_child_only_parent_root(self):
        """When list contains parent and child, only parent is root.

        description: _get_root_modules([parent, child]) where child is parent.child.
        expectation: len(roots)==1, parent in roots, child not in roots.
        feature: fully_shard _get_root_modules parent-child.
        """
        # Arrange
        parent = ParentModule()
        child = parent.child
        # Act
        roots = _get_root_modules([parent, child])
        # Assert
        self.assertEqual(len(roots), 1)
        self.assertIn(parent, roots)
        self.assertNotIn(child, roots)

    def test_single_module_is_root(self):
        """Single module in list is root.

        description: _get_root_modules([mod]) with one module.
        expectation: len(roots)==1, mod in roots.
        feature: fully_shard _get_root_modules single.
        """
        # Arrange
        mod = SimpleLinear(4, 4)
        # Act
        roots = _get_root_modules([mod])
        # Assert
        self.assertEqual(len(roots), 1)
        self.assertIn(mod, roots)

    def test_three_siblings_all_roots(self):
        """Three sibling modules are all roots.

        description: _get_root_modules([m1, m2, m3]) with three siblings.
        expectation: len(roots)==3, m1, m2, m3 all in roots.
        feature: fully_shard _get_root_modules multiple siblings.
        """
        # Arrange
        m1, m2, m3 = SimpleLinear(4, 4), SimpleLinear(4, 4), SimpleLinear(4, 4)
        # Act
        roots = _get_root_modules([m1, m2, m3])
        # Assert
        self.assertEqual(len(roots), 3)
        self.assertIn(m1, roots)
        self.assertIn(m2, roots)
        self.assertIn(m3, roots)


class TestValidateModuleForFullyShard(unittest.TestCase):
    """Unit tests for _validate_module_for_fully_shard (module/list and platform checks)."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.device = torch.device("cpu")

    def test_single_module_valid(self):
        """Single nn.Module passes validation.

        description: _validate_module_for_fully_shard(mod, PYTORCH) with nn.Module.
        expectation: No exception.
        feature: fully_shard _validate_module_for_fully_shard single module.
        """
        # Arrange
        mod = SimpleLinear(4, 4)
        # Act & Assert (no raise)
        _validate_module_for_fully_shard(mod)

    def test_list_of_modules_valid(self):
        """List of nn.Module passes validation (Torch platform).

        description: _validate_module_for_fully_shard([mod1, mod2], PYTORCH).
        expectation: No exception.
        feature: fully_shard _validate_module_for_fully_shard list.
        """
        # Arrange
        mods = [SimpleLinear(4, 4), SimpleLinear(4, 4)]
        # Act & Assert (no raise)
        _validate_module_for_fully_shard(mods)

    def test_empty_list_raises(self):
        """Empty list raises ValueError.

        description: _validate_module_for_fully_shard([], PYTORCH).
        expectation: ValueError with 'empty list' in message.
        feature: fully_shard _validate_module_for_fully_shard empty list.
        """
        # Act & Assert
        with self.assertRaises(ValueError) as ctx:
            _validate_module_for_fully_shard([])
        self.assertIn("empty list", str(ctx.exception))

    def test_list_with_non_module_raises(self):
        """List containing non-Module raises ValueError.

        description: _validate_module_for_fully_shard([mod, 1], PYTORCH).
        expectation: ValueError mentioning index 1.
        feature: fully_shard _validate_module_for_fully_shard type check.
        """
        # Arrange
        mod = SimpleLinear(4, 4)
        # Act & Assert
        with self.assertRaises(ValueError) as ctx:
            _validate_module_for_fully_shard([mod, 1])
        self.assertIn("index 1", str(ctx.exception))

    def test_non_module_raises(self):
        """Non-Module input raises ValueError (via _check_module_valid).

        description: _validate_module_for_fully_shard('not a module', PYTORCH).
        expectation: ValueError with 'nn.Module' in message.
        feature: fully_shard _validate_module_for_fully_shard single non-module.
        """
        # Act & Assert
        with self.assertRaises(ValueError) as ctx:
            _validate_module_for_fully_shard("not a module")
        self.assertIn("nn.Module", str(ctx.exception))


class TestCoreApiHelpersTorch(unittest.TestCase):
    """Unit tests for torch-side fully_shard API helpers."""

    class FakeDTensor:
        """Small DTensor stand-in used at the API boundary."""

        def __init__(self, local):
            self._local = local
            self.local_shape = tuple(local.shape)
            self.shape = tuple(local.shape)
            self.device_mesh = "mesh"
            self.layout = None
            self.placements = ("placement",)

        def to_local(self):
            return self._local

    def test_resolve_local_tensor_accepts_dtensor_and_local_plain_tensor(self):
        """Loading should accept DTensor payloads and tensors already matching the local shard."""
        local = torch.ones(2)
        dtensor_local = local + 1
        target = self.FakeDTensor(local)

        with patch("hyper_parallel.core.fully_shard.api.DTensor", self.FakeDTensor):
            self.assertIs(_resolve_local_tensor("weight", self.FakeDTensor(dtensor_local), target), dtensor_local)
            self.assertIs(_resolve_local_tensor("weight", local, target), local)

    @patch("hyper_parallel.core.fully_shard.api.distribute_tensor")
    def test_resolve_local_tensor_distributes_global_tensor_and_rejects_bad_shape(self, mock_distribute):
        """Global tensors should be distributed before copying into a DTensor shard."""
        target = self.FakeDTensor(torch.zeros(2))
        target.local_shape = (2,)
        target.shape = (4,)
        target.layout = SimpleNamespace(alias_placements=("alias",))
        local_result = torch.full((2,), 3.0)
        mock_distribute.return_value = SimpleNamespace(to_local=MagicMock(return_value=local_result))

        self.assertIs(_resolve_local_tensor("weight", torch.ones(4), target), local_result)
        mock_distribute.assert_called_once()
        self.assertEqual(mock_distribute.call_args.args[1:], ("mesh", ("alias",)))
        with self.assertRaisesRegex(ValueError, "matches neither local shard"):
            _resolve_local_tensor("weight", torch.ones(3), target)

    def test_normalize_replicate_params_accepts_parameters_and_rejects_plain_objects(self):
        """replicate_params should contain only Parameters or DTensor-managed params."""
        param = nn.Parameter(torch.ones(2))

        self.assertEqual(_normalize_replicate_params(None), set())
        self.assertEqual(_normalize_replicate_params({param}), {param})
        with self.assertRaisesRegex(TypeError, "replicate_params"):
            _normalize_replicate_params({object()})

    def test_check_hsdp_input_valid_torch_rejects_invalid_dtype_and_comm_options(self):
        """Torch input validation should enforce dtype and scalar option contracts."""
        module = SimpleLinear(4, 4)
        valid_args = HsdpValidationOptions(
            shard_size=1,
            threshold=0,
            optimizer_level="level1",
            enable_grad_accumulation=False,
            grad_scale=1.0,
            reduce_dtype=torch.float32,
            comm_async=False,
            comm_fusion=False,
            bucket_size=0,
        )

        _check_hsdp_input_valid(module, valid_args)
        for key, value in [("reduce_dtype", "float32"), ("comm_async", 0), ("comm_fusion", 0), ("bucket_size", -2)]:
            bad_args = valid_args._replace(**{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                _check_hsdp_input_valid(module, bad_args)

    @patch("hyper_parallel.core.fully_shard.api.get_device_handle")
    def test_get_device_from_mesh_uses_torch_device_handle(self, mock_get_device_handle):
        """Torch mesh devices should resolve through the backend device handle."""
        device_handle = MagicMock()
        device_handle.is_available.return_value = True
        device_handle.current_device.return_value = "cpu"
        mock_get_device_handle.return_value = device_handle

        self.assertEqual(_get_device_from_mesh(SimpleNamespace(device_type="npu")), torch.device("cpu"))
        mock_get_device_handle.assert_called_once_with("npu")

        mock_get_device_handle.return_value = None
        with self.assertRaisesRegex(ValueError, "can't find device_handle"):
            _get_device_from_mesh(SimpleNamespace(device_type="cuda"))

    @patch("hyper_parallel.core.fully_shard.api.get_model_state_dict_impl")
    @patch("hyper_parallel.core.fully_shard.api.wait_grad_handle")
    def test_state_dict_and_stream_helpers_delegate_to_impl(self, mock_wait_grad_handle, mock_get_model_state_dict):
        """Public helpers should delegate to the torch implementation and grad-handle wait."""
        model = SimpleNamespace()
        options = SimpleNamespace(kind="full")
        state_dict = {"weight": torch.ones(1)}
        mock_get_model_state_dict.return_value = state_dict

        self.assertIs(get_model_state_dict(model, options=options), state_dict)
        mock_get_model_state_dict.assert_called_once_with(model, options=options)

        hsdp_sync_stream()
        mock_wait_grad_handle.assert_called_once_with()

class TestFullyShardListAPI(unittest.TestCase):
    """Unit tests for fully_shard list support (mocked to avoid NPU/dist)."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.device = torch.device("cpu")

    def _create_mock_mesh(self):
        """Create mock DeviceMesh to avoid distributed init."""
        mesh = MagicMock()
        mesh.ndim = 1
        return mesh

    def test_source_shard_infos_validation_requires_complete_managed_parameter_map(self):
        """TP metadata must cover exactly the parameters managed by one fully_shard call."""
        first = nn.Parameter(torch.ones(2))
        second = nn.Parameter(torch.ones(2))
        external = nn.Parameter(torch.ones(2))
        managed = {first, second}
        metadata = SourceShardMetaInfo(self._create_mock_mesh(), (Replicate(),))

        with self.assertRaisesRegex(ValueError, "cover every parameter"):
            _validate_managed_params_source_shard_infos(managed, {first: metadata})
        with self.assertRaisesRegex(ValueError, "not managed"):
            _validate_managed_params_source_shard_infos(
                managed, {first: metadata, second: metadata, external: metadata}
            )
        with self.assertRaisesRegex(ValueError, "SourceShardMetaInfo"):
            _validate_managed_params_source_shard_infos(managed, {first: metadata, second: object()})
        origin_metadata = SourceShardMetaInfo(self._create_mock_mesh(), (Replicate(),), origin_is_dtensor=True)
        with self.assertRaisesRegex(ValueError, "origin_is_dtensor"):
            _validate_managed_params_source_shard_infos(managed, {first: metadata, second: origin_metadata})

    def test_source_shard_infos_rejects_native_dtensor_mixing(self):
        """The explicit plain-parameter map cannot be mixed with native DTensor parameters."""
        parameter = nn.Parameter(torch.ones(2))
        metadata = {parameter: SourceShardMetaInfo(self._create_mock_mesh(), (Replicate(),))}

        with patch(
            "hyper_parallel.core.fully_shard.api.DTensor",
            nn.Parameter,
        ), self.assertRaisesRegex(ValueError, "native DTensor"):
            _validate_managed_params_source_shard_infos({parameter}, metadata)

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_source_shard_infos_is_forwarded_by_fully_shard(self, mock_get_device):
        """The validated parameter-identity map reaches the scheduler initialization."""
        mock_get_device.return_value = self.device
        mesh = self._create_mock_mesh()
        module = SimpleLinear(2, 2)
        metadata = SourceShardMetaInfo(mesh, (Replicate(),))
        source_shard_infos = {
            module.weight: metadata,
            module.bias: metadata,
        }

        with patch.object(HSDPModule, "hsdp_init") as mock_hsdp_init:
            fully_shard(module, mesh=mesh, source_shard_infos=source_shard_infos)

        self.assertIs(mock_hsdp_init.call_args.kwargs["source_shard_infos"], source_shard_infos)

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_source_shard_infos_none_is_forwarded_as_none(self, mock_get_device):
        """A missing TP metadata map should remain None through fully_shard initialization."""
        mock_get_device.return_value = self.device
        module = SimpleLinear(2, 2)
        mesh = self._create_mock_mesh()

        with patch.object(HSDPModule, "hsdp_init") as mock_hsdp_init:
            fully_shard(module, mesh=mesh, source_shard_infos=None)

        self.assertIsNone(mock_hsdp_init.call_args.kwargs["source_shard_infos"])

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_fully_shard_single_module_returns_module(self, mock_get_device):
        """fully_shard with single module returns the same module (in-place).

        description: fully_shard(mod, mesh=..., ) with hsdp_init mocked; check return.
        expectation: result is mod, type nn.Module.
        feature: fully_shard single-module return contract.
        """
        # Arrange
        mock_get_device.return_value = self.device
        mesh = self._create_mock_mesh()
        mod = SimpleLinear(4, 4)
        # Act
        with patch(
            "hyper_parallel.core.fully_shard.api.HSDPModule.hsdp_init",
            lambda self, *a, **k: None,
        ):
            result = fully_shard(
                mod,
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy=_default_mp_policy(),
            )
        # Assert
        self.assertIs(result, mod)
        self.assertIsInstance(result, nn.Module)

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_fully_shard_list_returns_list(self, mock_get_device):
        """fully_shard with list returns the same list (in-place).

        description: Call fully_shard on a list of modules; result is the same list object.
        expectation: result is modules_list, len 2, in-place modification.
        feature: fully_shard list API return value contract.
        """
        # Arrange
        mock_get_device.return_value = self.device
        mesh = self._create_mock_mesh()
        linear1 = SimpleLinear(4, 4)
        linear2 = SimpleLinear(4, 4)
        modules_list = [linear1, linear2]
        # Act
        def fake_hsdp_init_noop(self, *_args, **_kwargs):
            self.hsdp_scheduler = MagicMock()

        with patch(
            "hyper_parallel.core.fully_shard.api.HSDPModule.hsdp_init",
            fake_hsdp_init_noop,
        ):
            result = fully_shard(
                modules_list,
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy=_default_mp_policy(),
            )
        # Assert
        self.assertIs(result, modules_list)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_fully_shard_list_root_filtering(self, mock_get_device):
        """fully_shard with parent+child list filters to root only.

        description: fully_shard([parent, child]); only parent is root, result still same list.
        expectation: result is modules_list, len 2 (list unchanged; init uses roots internally).
        feature: fully_shard list API root filtering.
        """
        # Arrange
        mock_get_device.return_value = self.device
        mesh = self._create_mock_mesh()
        parent = ParentModule()
        child = parent.child
        modules_list = [parent, child]
        # Act
        with patch(
            "hyper_parallel.core.fully_shard.api.HSDPModule.hsdp_init",
            lambda self, *a, **k: None,
        ):
            result = fully_shard(
                modules_list,
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy=_default_mp_policy(),
            )
        # Assert
        self.assertIs(result, modules_list)
        self.assertEqual(len(result), 2)

    def test_fully_shard_empty_list_raises(self):
        """fully_shard with empty list raises ValueError.

        description: fully_shard([], mesh=...) before device/mesh use.
        expectation: ValueError with 'empty list' in message.
        feature: fully_shard list API empty list validation.
        """
        # Arrange (validation runs before _get_device_from_mesh)
        mesh = self._create_mock_mesh()
        # Act & Assert
        with self.assertRaises(ValueError) as ctx:
            fully_shard(
                [],
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy=_default_mp_policy(),
            )
        self.assertIn("empty list", str(ctx.exception))

    @patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh")
    def test_fully_shard_list_second_root_has_scheduler_and_unshard_prefetch_ok(
        self, mock_get_device
    ):
        """fully_shard([m1, m2]) backfills hsdp_scheduler to m2; m2.unshard() and prefetch work.

        description: Multi-root list; second root gets same scheduler, unshard/reshard/prefetch ok.
        expectation: result is modules_list, linear2.hsdp_scheduler is linear1.hsdp_scheduler; no error.
        feature: fully_shard list API scheduler backfill and non-first root usage.
        """
        mock_get_device.return_value = self.device
        mesh = self._create_mock_mesh()
        linear1 = SimpleLinear(4, 4)
        linear2 = SimpleLinear(4, 4)
        modules_list = [linear1, linear2]
        scheduler_mock = MagicMock()
        scheduler_mock.hsdp_state = MagicMock()

        def fake_hsdp_init(self, *_args, **_kwargs):
            self.hsdp_scheduler = scheduler_mock

        with patch(
            "hyper_parallel.core.fully_shard.api.HSDPModule.hsdp_init",
            fake_hsdp_init,
        ):
            result = fully_shard(
                modules_list,
                mesh=mesh,
                reshard_after_forward=True,
                mp_policy=_default_mp_policy(),
            )
        self.assertIs(result, modules_list)
        self.assertIs(linear2.hsdp_scheduler, linear1.hsdp_scheduler)
        linear2.unshard()
        linear2.reshard()
        linear1.set_modules_to_forward_prefetch([linear2])
        linear1.set_modules_to_backward_prefetch([linear2])


class TestModuleControlScope(unittest.TestCase):
    """Check control scopes and gradient clearing on shared module groups."""

    def test_reduce_interval_applies_to_entire_tree_and_survives_reset(self):
        """Root configuration must reach every child when contexts are shared."""
        root = ParentModule()
        for module in (root, root.child):
            _extend_module_with_hsdp_interface(module)
            scheduler = object.__new__(HSDPSchedulerV2)
            scheduler.cell = module
            scheduler.scheduler_ctx = HSDPSchedulerContext()
            scheduler.scheduler_state = None
            scheduler.reshard_after_forward = True
            scheduler.comm_fusion_policy = SimpleNamespace(enable_comm_fusion=False)
            scheduler.hsdp_state = MagicMock(param_group=None)
            scheduler.mp_policy = _default_mp_policy()
            scheduler.forward_prefetch_cells = []
            scheduler._fsdp_group_post_pending = None
            scheduler._backup_forward_fetch = None
            scheduler._init_params_fqn = MagicMock()
            scheduler._lazy_init_all_states = MagicMock()
            module.hsdp_scheduler = scheduler

        root.set_reduce_comm_interval()
        self.assertEqual(root.hsdp_scheduler.scheduler_ctx.reduce_interval, 1)
        root.set_reduce_comm_interval(2)
        root.child.set_reduce_comm_interval(0)
        with self.assertRaisesRegex(ValueError, "child FSDP wait depth must match"):
            root.hsdp_scheduler._hsdp_forward_pre_hook(root, (), {})
        root.child.set_reduce_comm_interval(2)
        root.hsdp_scheduler._hsdp_forward_pre_hook(root, (), {})

        self.assertIs(root.child.hsdp_scheduler.scheduler_ctx, root.hsdp_scheduler.scheduler_ctx)
        self.assertEqual(root.child.hsdp_scheduler.hsdp_state.scheduler_ctx.reduce_interval, 2)
        with self.assertRaisesRegex(ValueError, "before the root module's first forward"):
            root.set_reduce_comm_interval(3)
        root.reset_iter_state()
        self.assertEqual(root.hsdp_scheduler.scheduler_ctx.reduce_interval, 2)

    def test_reduce_interval_validation_and_fused_configuration(self):
        """Feature: Selective FSDP communication fusion.

        Description: Set several wait depths on an initialized fused root.
        Expectation: Every non-negative integer is accepted and invalid intervals raise ValueError.
        """
        module = HSDPModule()
        with self.assertRaisesRegex(ValueError, "fully_shard"):
            module.set_reduce_comm_interval(2)
        module.hsdp_scheduler = SimpleNamespace(
            scheduler_ctx=HSDPSchedulerContext(),
            comm_fusion_policy=SimpleNamespace(enable_comm_fusion=True),
        )
        for interval in (True, False, -1, 1.0, "2", None):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "non-negative integer"):
                module.set_reduce_comm_interval(interval)
        for interval in (0, 1, 2, 8):
            module.set_reduce_comm_interval(interval)
            self.assertEqual(module.hsdp_scheduler.scheduler_ctx.reduce_interval, interval)

    def test_controls_allow_outer_override_and_respect_recurse(self):
        """Feature: FSDP module control scope.
        Description: Apply local controls and then an outer recursive update.
        Expectation: Local settings persist until the recursive update overrides them.
        """
        class Unit(HSDPModule, nn.Module):
            def __init__(self, scheduler: Optional[MagicMock] = None) -> None:
                """Create an FSDP test module with an optional shared scheduler."""
                nn.Module.__init__(self)
                HSDPModule.__init__(self)
                self.hsdp_scheduler = scheduler if scheduler is not None else MagicMock()

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                """Return inputs unchanged for the module control test."""
                return inputs

        for method, control in (
            ("set_requires_gradient_sync", "set_requires_grad_sync"),
            ("set_requires_all_reduce", "set_requires_all_reduce"),
            ("set_reshard_after_forward", "set_reshard_after_forward"),
            ("set_reshard_after_backward", "set_reshard_after_backward"),
        ):
            with self.subTest(method=method):
                root = Unit()
                root.norm = Unit()
                root.head = Unit(root.norm.hsdp_scheduler)
                getattr(root.head, method)(False, recurse=False)
                getattr(root, method)(False, recurse=False)
                getattr(root.hsdp_scheduler, control).assert_called_once_with(False)
                getattr(root.norm.hsdp_scheduler, control).assert_called_once_with(False)
                root.hsdp_scheduler.reset_mock()
                getattr(root, method)(True)
                getattr(root.hsdp_scheduler, control).assert_called_once_with(True)
                child_control = getattr(root.norm.hsdp_scheduler, control)
                self.assertEqual(child_control.call_count, 3)
                self.assertEqual(child_control.call_args.args, (True,))

    def test_invalid_recurse_is_rejected(self):
        """Feature: FSDP module control scope.
        Description: Pass non-boolean control and recursion options to each public control.
        Expectation: Each control rejects the invalid values.
        """
        module = MagicMock(spec=HSDPModule)
        for method in (
            "set_requires_gradient_sync",
            "set_requires_all_reduce",
            "set_reshard_after_forward",
            "set_reshard_after_backward",
        ):
            with self.subTest(method=method, invalid="control"), self.assertRaisesRegex(ValueError, "must be bool"):
                getattr(HSDPModule, method)(module, "invalid")
            with self.subTest(method=method, invalid="recurse"), self.assertRaisesRegex(ValueError, "recurse"):
                getattr(HSDPModule, method)(module, True, recurse="invalid")

    def test_zero_grad_accepts_set_to_none(self):
        """Feature: FSDP gradient clearing.
        Description: Clear a gradient with both set_to_none values.
        Expectation: The gradient is zeroed or set to None as requested.
        """
        class Unit(HSDPModule, nn.Module):
            def __init__(self) -> None:
                """Create an FSDP test module with one trainable parameter."""
                nn.Module.__init__(self)
                HSDPModule.__init__(self)
                self.weight = nn.Parameter(torch.ones(3))

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                """Return inputs unchanged for the gradient clearing test."""
                return inputs

        unit = Unit()
        unit.weight.grad = torch.ones(3)
        unit.zero_grad(set_to_none=False)
        torch.testing.assert_close(unit.weight.grad, torch.zeros(3))
        unit.zero_grad(set_to_none=True)
        self.assertIsNone(unit.weight.grad)

if __name__ == "__main__":
    unittest.main()
