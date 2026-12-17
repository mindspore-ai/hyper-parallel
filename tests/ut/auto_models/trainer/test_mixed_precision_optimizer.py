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
"""Unit tests for Megatron-aligned fp32 main parameter optimization."""
# pylint: disable=wrong-import-position,abstract-method

import copy
import logging
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch


# Snapshot logging.Logger attributes before importing optimizer modules, whose
# imports patch rank-aware helpers onto logging.Logger.
_LOGGING_HELPER_NAMES = (
    "info_rank0",
    "warning_rank0",
    "debug_rank0",
    "info_once",
    "warning_once",
)
_LOGGER_ATTR_SENTINEL = object()
_LOGGER_ATTR_SNAPSHOT = {
    helper_name: getattr(logging.Logger, helper_name, _LOGGER_ATTR_SENTINEL)
    for helper_name in _LOGGING_HELPER_NAMES
}

import torch  # pylint: disable=wrong-import-position
from torch import nn  # pylint: disable=wrong-import-position

from hyper_parallel import DeviceMesh, DTensor, Replicate, Shard, SkipDTensorDispatch
from hyper_parallel.components.optim.mixed_precision_optimizer import (
    Float16OptimizerWithFloat16Params,
    _gradient_for_param,
)
from hyper_parallel.components.optim.builders import Muon
from hyper_parallel.components.checkpoint.dcp_checkpointer import (
    DistributedCheckpointer,
    initialize_optimizer_state,
)
from hyper_parallel.core.optimizer.adamw import AdamW as CoreAdamW
from hyper_parallel.core.optimizer.muon import Muon as CoreMuon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.models._transformers.model_builder import _validate_optimize_dtype
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.runtime.model_integration import DisabledModelIntegrationSession
from hyper_parallel.core.distributed_checkpoint import (
    save as dcp_save,
)
from tests.common.mark_utils import arg_mark


def tearDownModule() -> None:  # pylint: disable=invalid-name
    """Restore logging.Logger attributes patched by optimizer module imports."""
    for helper_name, original in _LOGGER_ATTR_SNAPSHOT.items():
        if original is _LOGGER_ATTR_SENTINEL:
            if hasattr(logging.Logger, helper_name):
                delattr(logging.Logger, helper_name)
        else:
            setattr(logging.Logger, helper_name, original)


class _MixedDtypeModel(nn.Module):
    """Model containing one low-precision and one native-fp32 parameter."""

    def __init__(self) -> None:
        """Register low-precision and native-fp32 parameters."""
        super().__init__()
        self.low = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        self.fp32 = nn.Parameter(torch.tensor([3.0], dtype=torch.float32))


class _TwoLowPrecisionModel(nn.Module):
    """Model with two low-precision parameters for partial-state validation."""

    def __init__(self) -> None:
        """Register two independently checkpointed parameters."""
        super().__init__()
        self.first = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        self.second = nn.Parameter(torch.full((2,), 2.0, dtype=torch.bfloat16))


def _build_optimizer() -> tuple[
        _MixedDtypeModel,
        Float16OptimizerWithFloat16Params,
]:
    """Build a production AdamW chain behind the mixed-precision wrapper."""
    model = _MixedDtypeModel()
    for name, parameter in model.named_parameters():
        parameter.model_name = name
        parameter.main_grad = None
    leaf_optimizer = CoreAdamW(
        [{"params": list(model.parameters()), "lr": 0.25}],
        lr=0.25,
    )
    chained_optimizer = ChainedOptimizer(
        model,
        {"adamw": leaf_optimizer},
    )
    wrapper = Float16OptimizerWithFloat16Params(chained_optimizer, model)
    return model, wrapper


def _optimizer_parameters(optimizer: Any) -> list[nn.Parameter]:
    """Return parameters routed through an optimizer's groups."""
    return [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]


def _build_two_parameter_optimizer() -> Float16OptimizerWithFloat16Params:
    """Build a wrapper with two distinct fp32 main-parameter state keys."""
    model = _TwoLowPrecisionModel()
    optimizer = ChainedOptimizer(
        model,
        {"adamw": CoreAdamW(model.parameters(), lr=0.01)},
    )
    return Float16OptimizerWithFloat16Params(optimizer, model)


def _muon_grouping_parameters(muon_optimizer: Any) -> list[nn.Parameter]:
    """Return parameters referenced by Muon's HSDP grouping cache."""
    # pylint: disable=protected-access
    return [
        parameter
        for no_comm_params, hsdp_groups in muon_optimizer._hsdp_grouping.values()
        for parameter in (
            list(no_comm_params)
            + [record.param for group in hsdp_groups for record in group.records]
        )
    ]


def _muon_assignment_parameters(muon_optimizer: Any) -> list[nn.Parameter]:
    """Return parameters referenced by Muon's HSDP assignment cache."""
    # pylint: disable=protected-access
    return [
        parameter
        for assignment in muon_optimizer._hsdp_assignment_batches.values()
        for parameter in assignment["no_comm"]
    ]


def _muon_step_parameters(muon_optimizer: Any) -> list[nn.Parameter]:
    """Return parameters referenced by Muon's unsharded step cache."""
    return [
        parameter
        for parameters in muon_optimizer.unshard_params_by_group.values()
        for parameter in parameters
    ]


def _assert_serialized_adamw_muon_state(
        test_case: unittest.TestCase,
        state_dict: dict,
        expected_adam_config: dict,
        expected_muon_config: dict,
) -> None:
    """Check serialized optimizer keys and per-optimizer configuration."""
    test_case.assertIn("state.adam_weight.exp_avg", state_dict)
    test_case.assertIn("state.adam_weight.exp_avg_sq", state_dict)
    test_case.assertIn("state.muon_weight.momentum_buffer", state_dict)
    for parameter_name, expected_config in (
            ("adam_weight", expected_adam_config),
            ("muon_weight", expected_muon_config),
    ):
        for config_name, expected_value in expected_config.items():
            with test_case.subTest(parameter=parameter_name, config_name=config_name):
                test_case.assertEqual(
                    state_dict[f"param_groups.{parameter_name}.{config_name}"],
                    expected_value,
                )
    test_case.assertNotIn("param_groups.adam_weight.momentum", state_dict)
    test_case.assertNotIn("param_groups.muon_weight.betas", state_dict)


def _assert_restored_adamw_muon_state(
        test_case: unittest.TestCase,
        model: nn.Module,
        adam: CoreAdamW,
        muon: CoreMuon,
        state_dict: dict,
        expected_adam_config: dict,
        expected_muon_config: dict,
        expected_main_params: dict,
) -> None:
    """Check restored moments, optimizer configs, and fp32 main parameters."""
    test_case.assertTrue(
        torch.equal(
            adam.state[model.adam_weight.main_param]["exp_avg"],
            state_dict["state.adam_weight.exp_avg"],
        )
    )
    test_case.assertTrue(
        torch.equal(
            muon.state[model.muon_weight.main_param]["momentum_buffer"],
            state_dict["state.muon_weight.momentum_buffer"],
        )
    )
    for leaf_optimizer, expected_config in (
            (adam, expected_adam_config),
            (muon, expected_muon_config),
    ):
        for config_name, expected_value in expected_config.items():
            with test_case.subTest(loaded_optimizer=type(leaf_optimizer).__name__, config_name=config_name):
                test_case.assertEqual(leaf_optimizer.param_groups[0][config_name], expected_value)
    model_parameters = dict(model.named_parameters())
    for parameter_fqn, expected_main_param in expected_main_params.items():
        test_case.assertTrue(
            torch.equal(
                model_parameters[parameter_fqn].main_param,
                expected_main_param,
            )
        )


class TestFloat16OptimizerWithFloat16Params(unittest.TestCase):
    """Cover group routing, gradient movement, copy-back, reset, and DCP state."""

    def test_initialize_hyper_optimizer_state_without_step(self):
        """Materialize AdamW and Muon checkpoint state without optimizer updates.

        Feature: Lazy optimizer-state checkpoint restore.
        Description: Initialize a chained Hyper AdamW/Muon optimizer before DCP load.
        Expectation: Required zero state exists without calling either optimizer step.
        """
        model = nn.Module()
        adamw_param = nn.Parameter(torch.tensor([1.0, 2.0]))
        muon_param = nn.Parameter(torch.arange(4.0).reshape(2, 2))
        model.register_parameter("adamw_param", adamw_param)
        model.register_parameter("muon_param", muon_param)
        adamw = CoreAdamW([adamw_param], lr=0.1)
        muon = CoreMuon([muon_param], lr=0.1)
        optimizer = ChainedOptimizer(model, {"adamw": adamw, "muon": muon})
        expected_adamw = torch.clone(adamw_param)
        expected_muon = torch.clone(muon_param)

        with patch.object(adamw, "step", side_effect=AssertionError("AdamW step called")), \
                patch.object(muon, "step", side_effect=AssertionError("Muon step called")):
            self.assertTrue(initialize_optimizer_state(optimizer))

        self.assertEqual(adamw.param_groups[0]["step"], 0)
        self.assertEqual(muon.param_groups[0]["step"], 0)
        self.assertEqual(set(adamw.state[adamw_param]), {"exp_avg", "exp_avg_sq"})
        self.assertEqual(set(muon.state[muon_param]), {"momentum_buffer"})
        self.assertTrue(torch.equal(adamw.state[adamw_param]["exp_avg"], torch.zeros(2)))
        self.assertTrue(torch.equal(muon.state[muon_param]["momentum_buffer"], torch.zeros(2, 2)))
        self.assertTrue(torch.equal(adamw_param, expected_adamw))
        self.assertTrue(torch.equal(muon_param, expected_muon))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0)
    def test_initialize_hyper_optimizer_state_preserves_dtensor_layout(
            self,
            mock_get_rank,
    ):
        """Materialize optimizer moments with the parameter's DTensor layout.

        Feature: DTensor optimizer-state materialization.
        Description: Initialize AdamW and Muon state for sharded parameters.
        Expectation: Moments and exported state retain global and local layout.
        """
        del mock_get_rank
        mesh = DeviceMesh(
            "cpu",
            [0, 1],
            mesh_dim_names=("dp",),
            _init_backend=False,
        )
        model = nn.Module()
        parameter = nn.Parameter(
            DTensor.from_local(torch.ones(2), mesh, (Shard(0),))
        )
        model.register_parameter("weight", parameter)
        muon_parameter = nn.Parameter(
            DTensor.from_local(torch.ones(2, 2), mesh, (Shard(0),))
        )
        model.register_parameter("muon_weight", muon_parameter)
        adamw = CoreAdamW([parameter], lr=0.1)
        with patch.object(CoreMuon, "reset_optimizer_parameters"):
            muon = CoreMuon([muon_parameter], lr=0.1)
        optimizer = ChainedOptimizer(
            model,
            {"adamw": adamw, "muon": muon},
            flatten=True,
        )

        self.assertEqual(tuple(parameter.shape), (4,))
        self.assertTrue(initialize_optimizer_state(optimizer))

        exp_avg = adamw.state[parameter]["exp_avg"]
        self.assertIsInstance(exp_avg, DTensor)
        self.assertEqual(tuple(exp_avg.shape), (4,))
        self.assertEqual(tuple(exp_avg.to_local().shape), (2,))
        self.assertEqual(exp_avg.device_mesh.rank_list, mesh.rank_list)
        self.assertEqual(exp_avg.device_mesh.mesh_dim_names, mesh.mesh_dim_names)
        self.assertEqual(tuple(exp_avg.placements), (Shard(0),))
        momentum = muon.state[muon_parameter]["momentum_buffer"]
        self.assertIsInstance(momentum, DTensor)
        self.assertEqual(tuple(momentum.shape), (4, 2))
        self.assertEqual(tuple(momentum.to_local().shape), (2, 2))
        self.assertEqual(tuple(momentum.placements), (Shard(0),))

        state_dict = optimizer.state_dict()
        checkpoint_exp_avg = state_dict["state.weight.exp_avg"]
        self.assertIsInstance(checkpoint_exp_avg, DTensor)
        self.assertEqual(tuple(checkpoint_exp_avg.shape), (4,))
        self.assertEqual(tuple(checkpoint_exp_avg.to_local().shape), (2,))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0)
    def test_main_grad_and_adam_state_preserve_dtensor_layout(
            self,
            mock_get_rank,
    ):
        """Keep main gradients and Adam moments distributed through optimizer step.

        Feature: Mixed-precision DTensor optimizer step.
        Description: Bridge an FSDP main_grad to a sharded FP32 main parameter.
        Expectation: The optimizer gradient and Adam moment remain DTensors.
        """
        del mock_get_rank
        mesh = DeviceMesh(
            "cpu",
            [0, 1],
            mesh_dim_names=("dp",),
            _init_backend=False,
        )
        model = nn.Module()
        parameter = nn.Parameter(
            DTensor.from_local(
                torch.ones(2, dtype=torch.bfloat16),
                mesh,
                (Shard(0),),
            )
        )
        parameter.model_name = "weight"
        model.register_parameter("weight", parameter)
        adamw = CoreAdamW([parameter], lr=0.1)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(model, {"adamw": adamw}),
            model,
        )
        main_param = parameter.main_param
        gradient_mesh = DeviceMesh(
            "cpu",
            [0, 1],
            mesh_dim_names=("dp",),
            _init_backend=False,
        )
        self.assertIsNot(gradient_mesh, main_param.device_mesh)
        self.assertEqual(gradient_mesh.to_hash(), main_param.device_mesh.to_hash())
        parameter.main_grad = DTensor.from_local(
            torch.full((2,), 0.25, dtype=torch.float32),
            gradient_mesh,
            (Shard(0),),
        )

        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            optimizer.step()

        exp_avg = adamw.state[main_param]["exp_avg"]
        self.assertIsInstance(main_param.grad, DTensor)
        self.assertEqual(tuple(main_param.grad.shape), (4,))
        self.assertEqual(tuple(main_param.grad.to_local().shape), (2,))
        self.assertIsInstance(exp_avg, DTensor)
        self.assertEqual(tuple(exp_avg.shape), (4,))
        self.assertEqual(tuple(exp_avg.to_local().shape), (2,))

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=15)
    def test_empty_uneven_main_grad_preserves_optimizer_state_global_shape(
            self,
            mock_get_rank,
    ):
        """Keep logical optimizer-state shape on an empty uneven FSDP shard.

        Feature: Mixed-precision optimizer state for uneven DTensor shards.
        Description: Bind an empty local main_grad whose logical shape is non-empty.
        Expectation: Adam moments inherit the main_grad's global layout unchanged.
        """
        del mock_get_rank
        mesh = DeviceMesh(
            "cpu",
            list(range(16)),
            mesh_dim_names=("fsdp",),
            _init_backend=False,
        )
        model = nn.Module()
        parameter = nn.Parameter(
            DTensor.from_local(
                torch.empty(0, dtype=torch.bfloat16),
                mesh,
                (Shard(0, uneven_shard=True),),
                shape=(16,),
                stride=(1,),
            )
        )
        parameter.model_name = "sinks"
        model.register_parameter("sinks", parameter)
        adamw = CoreAdamW([parameter], lr=0.1)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(model, {"adamw": adamw}),
            model,
        )
        main_param = parameter.main_param
        gradient_mesh = DeviceMesh(
            "cpu",
            list(range(16)),
            mesh_dim_names=("fsdp",),
            _init_backend=False,
        )
        main_gradient = DTensor.from_local(
            torch.empty(0, dtype=torch.float32),
            gradient_mesh,
            (Shard(0, uneven_shard=True),),
            shape=(16,),
            stride=(1,),
        )
        parameter.main_grad = main_gradient

        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            optimizer.step()

        exp_avg = adamw.state[main_param]["exp_avg"]
        self.assertIs(main_param.grad, main_gradient)
        self.assertIsInstance(exp_avg, DTensor)
        self.assertEqual(tuple(exp_avg.shape), (16,))
        self.assertEqual(tuple(exp_avg.to_local().shape), (0,))
        self.assertEqual(tuple(exp_avg.placements), (Shard(0, uneven_shard=True),))

    def test_groups_separate_low_precision_and_native_fp32_params(self):
        """Separate low-precision and native fp32 parameters.

        Feature: Mixed-precision main-parameter grouping.
        Description: Route bfloat16 and fp32 parameters through the wrapper.
        Expectation: Only the bfloat16 parameter receives a distinct main copy.
        """
        model, optimizer = _build_optimizer()

        self.assertEqual(optimizer.float16_groups, [[model.low]])
        self.assertEqual(
            optimizer.fp32_from_float16_groups,
            [[model.low.main_param]],
        )
        self.assertEqual(optimizer.fp32_from_fp32_groups, [[model.fp32]])
        self.assertIsNot(model.low.main_param, model.low)
        self.assertEqual(model.low.main_param.dtype, torch.float32)
        self.assertIs(model.fp32.main_param, model.fp32)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0)
    def test_main_param_preserves_dtensor_layout_and_optimizer_metadata(
            self,
            mock_get_rank,
    ):
        """Preserve distributed layout and optimizer metadata.

        Feature: Distributed fp32 main-parameter construction.
        Description: Clone a bfloat16 distributed parameter for an optimizer.
        Expectation: Layout and model FQN metadata are retained.
        """
        del mock_get_rank
        mesh = DeviceMesh(
            "cpu",
            [0],
            mesh_dim_names=("dp",),
            _init_backend=False,
        )
        model = nn.Module()
        parameter = nn.Parameter(
            DTensor.from_local(
                torch.ones(2, dtype=torch.bfloat16),
                mesh,
                (Replicate(),),
            )
        )
        parameter.model_name = "weight"
        model.register_parameter("weight", parameter)

        leaf_optimizer = CoreAdamW([parameter], lr=0.1)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(model, {"adamw": leaf_optimizer}),
            model,
        )
        main_param = optimizer.fp32_from_float16_groups[0][0]

        self.assertIsInstance(main_param, DTensor)
        self.assertIs(main_param.device_mesh, mesh)
        self.assertEqual(tuple(main_param.placements), (Replicate(),))
        self.assertEqual(main_param.model_name, "weight")
        self.assertFalse(hasattr(main_param, "is_muon"))
        self.assertIs(optimizer.param_groups[0]["params"][0], main_param)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0)
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_adamw_step_preserves_dtensor_grad_and_state(
            self,
            mock_get_rank: Any,
    ) -> None:
        """Keep DTensor gradients and AdamW state through the fp32 main-param step.

        Feature: DTensor state for mixed-precision AdamW.
        Description: Prepare an FSDP-style main gradient and step AdamW through
            the shared trainer method used by BaseTrainer and VLMTrainer.
        Expectation: Gradients retain their layout before the step, AdamW moments
            remain DTensors, and the trainer clears consumed gradients afterward.
        """
        del mock_get_rank
        mesh = DeviceMesh(
            "cpu",
            [0],
            mesh_dim_names=("dp",),
            _init_backend=False,
        )
        model = nn.Module()
        parameter = nn.Parameter(
            DTensor.from_local(
                torch.ones(2, dtype=torch.bfloat16),
                mesh,
                (Replicate(),),
            )
        )
        parameter.model_name = "weight"
        model.register_parameter("weight", parameter)
        leaf_optimizer = CoreAdamW([parameter], lr=0.1)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(model, {"adamw": leaf_optimizer}),
            model,
        )
        parameter.main_grad = DTensor.from_local(
            torch.tensor([0.5, -0.25], dtype=torch.float32),
            mesh,
            (Replicate(),),
        )

        optimizer.prepare_grads()
        main_param = optimizer.fp32_from_float16_groups[0][0]
        self.assertIs(main_param.grad, parameter.main_grad)
        self.assertIsInstance(main_param.grad, DTensor)
        self.assertIs(main_param.grad.device_mesh, mesh)
        self.assertEqual(tuple(main_param.grad.placements), (Replicate(),))
        torch.testing.assert_close(
            main_param.grad.to_local(),
            torch.tensor([0.5, -0.25], dtype=torch.float32),
        )
        trainer = SimpleNamespace(
            optimizer=optimizer,
            model=model,
            lr_scheduler=None,
            model_integration=DisabledModelIntegrationSession(),
        )
        BaseTrainer.step_optimizers_and_schedulers(trainer)
        self.assertIsNone(main_param.grad)
        for state_name in ("exp_avg", "exp_avg_sq"):
            with self.subTest(state_name=state_name):
                state_tensor = leaf_optimizer.state[main_param][state_name]
                self.assertIsInstance(state_tensor, DTensor)
                self.assertEqual(
                    state_tensor.device_mesh.to_hash(),
                    mesh.to_hash(),
                )
                self.assertEqual(tuple(state_tensor.placements), (Replicate(),))

    def test_cast_gradients_releases_source_buffers(self):
        """Release each converted source before preparing the next parameter.

        Feature: Dtype-only gradient transfer and buffer lifetime.
        Description: Supply low-precision gradients through both grad owners.
        Expectation: Old tensors die before the next cast and FP32 values agree.
        """
        for gradient_dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=gradient_dtype):
                model, optimizer = _build_optimizer()
                model.low.main_grad = torch.tensor([0.5, -0.25], dtype=gradient_dtype)
                if gradient_dtype == model.low.dtype:
                    model.low.grad = model.low.main_grad
                model.fp32.main_grad = torch.ones(1, dtype=gradient_dtype)
                source_refs = [weakref.ref(model.low.main_grad), weakref.ref(model.fp32.main_grad)]

                def prepare_gradient(
                        parameter: nn.Parameter,
                        gradient: torch.Tensor,
                        next_parameter: nn.Parameter = model.fp32,
                        source_ref: weakref.ReferenceType = source_refs[0],
                ) -> torch.Tensor:
                    """Observe source lifetime without a mock retaining call arguments."""
                    if parameter is next_parameter:
                        self.assertIsNone(source_ref())
                    return _gradient_for_param(parameter, gradient)

                with patch(
                        "hyper_parallel.components.optim.mixed_precision_optimizer._gradient_for_param",
                        new=prepare_gradient,
                ):
                    optimizer.prepare_grads()

                self.assertTrue(all(source_ref() is None for source_ref in source_refs))
                self.assertIsNone(model.low.grad)
                self.assertIs(model.low.main_grad, model.low.main_param.grad)
                self.assertIs(model.fp32.main_grad, model.fp32.grad)
                torch.testing.assert_close(model.low.main_param.grad, torch.tensor([0.5, -0.25]))
                torch.testing.assert_close(model.fp32.grad, torch.ones(1))

    def test_grad_fallback_casts_and_releases_source(self):
        """Cast ordinary backward gradients without keeping low-precision owners.

        Feature: Non-FSDP mixed-precision gradient preparation.
        Description: Backpropagate into a BF16 parameter without main_grad.
        Expectation: The FP32 gradient has the same values and its source dies.
        """
        model, optimizer = _build_optimizer()
        model.low.sum().backward()
        source_ref = weakref.ref(model.low.grad)

        optimizer.prepare_grads()

        self.assertIsNone(source_ref())
        self.assertIsNone(model.low.grad)
        torch.testing.assert_close(model.low.main_param.grad, torch.ones(2))

    def test_gradient_device_mismatch_leaves_source_untouched(self):
        """Reject a device mismatch before casting or consuming gradients.

        Feature: Gradient device ownership remains with the producer.
        Description: Provide a meta-device gradient to CPU optimizer params.
        Expectation: Preparation fails without moving or dropping the source.
        """
        for gradient_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=gradient_dtype):
                model, optimizer = _build_optimizer()
                source_gradient = torch.ones(2, device="meta", dtype=gradient_dtype)
                model.low.main_grad = source_gradient

                with self.assertRaisesRegex(ValueError, "must already be on its parameter's device"):
                    optimizer.prepare_grads()

                self.assertIs(model.low.main_grad, source_gradient)
                self.assertIsNone(model.low.main_param.grad)

    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=1)
    def test_dtensor_cast_preserves_uneven_layout_and_releases_source(self, mock_get_rank):
        """Preserve logical shape when casting uneven, including empty, shards.

        Feature: DTensor gradient dtype conversion.
        Description: Prepare BF16 main_grad with an explicitly uneven layout.
        Expectation: Global metadata survives and the old local shard is freed.
        """
        del mock_get_rank
        mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("dp",), _init_backend=False)
        for local_size in (0, 1):
            with self.subTest(local_size=local_size):
                model = nn.Module()
                model.weight = nn.Parameter(DTensor.from_local(
                    torch.ones(local_size, dtype=torch.bfloat16), mesh,
                    (Shard(0, uneven_shard=True),), shape=(3,), stride=(1,),
                ))
                optimizer = Float16OptimizerWithFloat16Params(
                    ChainedOptimizer(model, {"adamw": CoreAdamW(model.parameters(), lr=0.1)}), model,
                )
                model.weight.main_grad = DTensor.from_local(
                    torch.full((local_size,), 0.5, dtype=torch.bfloat16), mesh,
                    (Shard(0, uneven_shard=True),), shape=(3,), stride=(1,),
                )
                gradient_ref = weakref.ref(model.weight.main_grad)
                local_ref = weakref.ref(model.weight.main_grad.to_local())

                with SkipDTensorDispatch(no_skip={torch.zeros_like}):
                    optimizer.prepare_grads()

                self.assertIsNone(gradient_ref())
                self.assertIsNone(local_ref())
                self.assertIsInstance(model.weight.main_param.grad, DTensor)
                self.assertEqual(tuple(model.weight.main_param.grad.shape), (3,))
                self.assertEqual(model.weight.main_param.grad.placements, (Shard(0, uneven_shard=True),))
                self.assertIs(model.weight.main_param.grad.device_mesh, mesh)
                torch.testing.assert_close(
                    model.weight.main_param.grad.to_local(), torch.full((local_size,), 0.5),
                )

    def test_prepare_step_copy_back_and_zero_grad(self):
        """Exercise gradient preparation, update, copy-back, and reset.

        Feature: Mixed-precision optimizer step lifecycle.
        Description: Apply main gradients through a leaf optimizer.
        Expectation: Main params update, model params copy back, and grads clear.
        """
        model, optimizer = _build_optimizer()
        original_model_low = model.low.detach().clone()  # pylint: disable=not-callable
        original_main_low = model.low.main_param.detach().clone()
        model.low.main_grad = torch.tensor([0.5, -0.25], dtype=torch.float32)
        model.fp32.main_grad = torch.tensor([1.0], dtype=torch.float32)

        optimizer.prepare_grads()
        optimizer.optimizer.step()

        torch.testing.assert_close(model.low, original_model_low)
        self.assertFalse(torch.equal(model.low.main_param, original_main_low))
        optimizer._copy_main_params_to_model_params()  # pylint: disable=protected-access
        torch.testing.assert_close(
            model.low.float(),
            model.low.main_param.to(dtype=torch.bfloat16).float(),
        )

        optimizer.zero_grad()
        self.assertIsNone(model.low.grad)
        self.assertIsNone(model.low.main_grad)
        self.assertIsNone(model.low.main_param.grad)
        self.assertIsNone(model.fp32.grad)
        self.assertIsNone(model.fp32.main_grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_extension_receives_writeback_without_rebuilding_main_weights(self) -> None:
        """Feature: Extension writeback with an independent main parameter.

        Description: Mark a model tensor as an extension and update its main weight.
        Expectation: Writeback runs, while reload never reconstructs the FP32 main weight.
        """
        model, optimizer = _build_optimizer()
        model.low._hp_fsdp_extension = True
        before = model.low.main_param.detach().clone()
        model.low.main_grad = torch.ones(2, dtype=torch.float32)
        optimizer.step()
        updated = model.low.main_param.detach().clone()
        self.assertFalse(torch.equal(updated, before))
        optimizer.reload_model_params()
        torch.testing.assert_close(model.low.main_param, updated)
        torch.testing.assert_close(model.low, updated.to(torch.bfloat16))

    def test_reload_model_params_uses_current_model_value(self):
        """Reload main parameters from model storage.

        Feature: Model-only mixed-precision restoration.
        Description: Change a model parameter while its main copy is stale.
        Expectation: Reload refreshes the fp32 main parameter from the model.
        """
        model, optimizer = _build_optimizer()
        with torch.no_grad():
            model.low.fill_(2.5)
            model.low.main_param.zero_()

        optimizer.reload_model_params()

        torch.testing.assert_close(
            model.low.main_param,
            model.low.float(),
        )

    def test_explicit_fp32_main_param_state_restores_unrepresentable_value(self):
        """Restore main-parameter values beyond bfloat16 precision.

        Feature: Fp32-main optimizer checkpoint state.
        Description: Save fp32 main values that cannot round-trip through bfloat16.
        Expectation: Loading restores the exact checkpointed fp32 values.
        """
        model, optimizer = _build_optimizer()
        with torch.no_grad():
            model.low.main_param.copy_(
                torch.tensor([1.0001, 2.0003], dtype=torch.float32)
            )
        state_dict = copy.deepcopy(optimizer.state_dict())
        expected = state_dict["_mixed_precision_optimizer"][
            "fp32_from_fp16_params"
        ]["low"].clone()
        with torch.no_grad():
            model.low.fill_(0)
            model.low.main_param.zero_()

        optimizer.load_state_dict(state_dict)

        self.assertTrue(torch.equal(model.low.main_param, expected))
        self.assertFalse(torch.equal(model.low.main_param, model.low.float()))

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
        return_value=1,
    )
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
        return_value=0,
    )
    def test_dcp_round_trip_restores_explicit_fp32_main_param(
            self,
            mock_get_rank,
            mock_get_world_size,
            mock_barrier,
    ):
        """Round-trip fp32 main weights through the DCP tensor format.

        Feature: Mixed-precision optimizer DCP state.
        Description: Persist a value that cannot round-trip through bfloat16.
        Expectation: Metadata exposes the main-param branch and DCP restores it exactly.
        """
        del mock_get_rank, mock_get_world_size, mock_barrier
        _, source_optimizer = _build_optimizer()
        with torch.no_grad():
            source_optimizer.fp32_from_float16_groups[0][0].copy_(
                torch.tensor([1.0001, 2.0003], dtype=torch.float32)
            )
        expected = source_optimizer.fp32_from_float16_groups[0][0].clone()

        with tempfile.TemporaryDirectory() as checkpoint_path:
            dcp_save(
                {"optimizer": source_optimizer.state_dict()},
                checkpoint_id=checkpoint_path,
                no_dist=True,
            )
            _, restored_optimizer = _build_optimizer()
            load_state = {"optimizer": restored_optimizer.state_dict()}
            DistributedCheckpointer().load(
                checkpoint_path,
                load_state,
            )

        restored_optimizer.load_state_dict(load_state["optimizer"])
        restored_main_param = restored_optimizer.fp32_from_float16_groups[0][0]
        self.assertTrue(torch.equal(restored_main_param, expected))

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
        return_value=1,
    )
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
        return_value=0,
    )
    def test_dcp_ordinary_optimizer_state_requires_main_params(
            self,
            mock_get_rank,
            mock_get_world_size,
            mock_barrier,
    ):
        """Reject missing main weights when optimizer loading is strict.

        Feature: Optimizer checkpoint completeness.
        Description: Request main weights absent from an ordinary checkpoint.
        Expectation: Planning fails before model or main weights are changed.
        """
        del mock_get_rank, mock_get_world_size, mock_barrier
        source_model = _MixedDtypeModel()
        with torch.no_grad():
            source_model.low.fill_(4.5)
        optimizer_model = _MixedDtypeModel().float()
        source_optimizer = ChainedOptimizer(
            optimizer_model,
            {"adamw": CoreAdamW(optimizer_model.parameters(), lr=0.01)},
        )

        with tempfile.TemporaryDirectory() as checkpoint_path:
            dcp_save(
                {
                    "model": source_model.state_dict(),
                    "optimizer": source_optimizer.state_dict(),
                },
                checkpoint_id=checkpoint_path,
                no_dist=True,
            )
            restored_model, restored_optimizer = _build_optimizer()
            load_state = {
                "model": restored_model.state_dict(),
                "optimizer": restored_optimizer.state_dict(),
            }
            expected_model = torch.clone(restored_model.low)
            expected_main = torch.clone(restored_model.low.main_param)
            with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete.*_mixed_precision_optimizer"):
                DistributedCheckpointer().load(checkpoint_path, load_state)

        self.assertIn("_mixed_precision_optimizer", load_state["optimizer"])
        torch.testing.assert_close(restored_model.low, expected_model, rtol=0, atol=0)
        torch.testing.assert_close(restored_model.low.main_param, expected_main, rtol=0, atol=0)

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
        return_value=1,
    )
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
        return_value=0,
    )
    def test_dcp_partial_main_param_state_fails(
            self,
            mock_get_rank,
            mock_get_world_size,
            mock_barrier,
    ):
        """Reject a checkpoint containing only part of the main-param subtree.

        Feature: Mixed-precision checkpoint integrity.
        Description: Remove one main-param FQN while retaining another.
        Expectation: Load planning reports the checkpoint as incomplete.
        """
        del mock_get_rank, mock_get_world_size, mock_barrier
        source_optimizer = _build_two_parameter_optimizer()
        source_state = source_optimizer.state_dict()
        source_main_params = source_state["_mixed_precision_optimizer"][
            "fp32_from_fp16_params"
        ]
        source_main_params.pop("second")

        with tempfile.TemporaryDirectory() as checkpoint_path:
            dcp_save(
                {"optimizer": source_state},
                checkpoint_id=checkpoint_path,
                no_dist=True,
            )
            restored_optimizer = _build_two_parameter_optimizer()
            load_state = {"optimizer": restored_optimizer.state_dict()}
            with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete"):
                DistributedCheckpointer().load(checkpoint_path, load_state)

    def test_ordinary_optimizer_state_has_no_main_param_branch(self):
        """Keep the ordinary optimizer checkpoint path structurally independent.

        Feature: Coexisting optimizer checkpoint branches.
        Description: Build the same model without the fp32 main-param wrapper.
        Expectation: Its state contains no mixed-precision optimizer subtree.
        """
        model = _MixedDtypeModel()
        optimizer = ChainedOptimizer(
            model,
            {"adamw": CoreAdamW(model.parameters(), lr=0.01)},
        )

        self.assertNotIn("_mixed_precision_optimizer", optimizer.state_dict())

    def test_ordinary_state_reloads_main_params_and_corrupt_state_fails(self):
        """Reload ordinary state and reject corrupted main-parameter state.

        Feature: Mixed-precision checkpoint validation.
        Description: Load state without the mixed subtree and with an incomplete subtree.
        Expectation: Ordinary state reloads from the model and incomplete state fails.
        """
        model, optimizer = _build_optimizer()
        with torch.no_grad():
            model.low.fill_(2.5)
            model.low.main_param.zero_()
        missing_state = optimizer.state_dict()
        missing_state.pop("_mixed_precision_optimizer")

        with self.assertLogs(
                "hyper_parallel.components.optim.mixed_precision_optimizer",
                level="WARNING",
        ) as logs:
            optimizer.load_state_dict(missing_state)
        torch.testing.assert_close(model.low.main_param, model.low.float())
        self.assertIn("cannot be recovered", "\n".join(logs.output))

        corrupt_state = optimizer.state_dict()
        corrupt_state["_mixed_precision_optimizer"][
            "fp32_from_fp16_params"
        ] = {}
        with self.assertRaisesRegex(RuntimeError, "missing fp32 main"):
            optimizer.load_state_dict(corrupt_state)

        invalid_state = optimizer.state_dict()
        invalid_state["_mixed_precision_optimizer"] = None
        with self.assertRaisesRegex(RuntimeError, "must be a mapping"):
            optimizer.load_state_dict(invalid_state)

    def test_native_fp32_only_wrapper_has_empty_main_param_state(self):
        """Allow an empty main-param state for a native-fp32 model.

        Feature: Mixed-precision checkpoint validation.
        Description: Wrap an optimizer whose model parameters are already fp32.
        Expectation: An empty main-param subtree needs no DCP tensor metadata.
        """
        model = nn.Linear(2, 2, bias=False)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(
                model,
                {"adamw": CoreAdamW(model.parameters(), lr=0.01)},
            ),
            model,
        )

        state_dict = optimizer.state_dict()
        optimizer.load_state_dict(state_dict)

        self.assertEqual(
            state_dict["_mixed_precision_optimizer"]["fp32_from_fp16_params"],
            {},
        )

    def test_chained_optimizer_uses_model_fqns_for_main_param_state(self):
        """Use model FQNs for main-parameter optimizer state.

        Feature: Chained optimizer checkpoint naming.
        Description: Create Adam state for fp32 main parameters.
        Expectation: Moment state remains keyed by original model FQNs.
        """
        model = _MixedDtypeModel()
        adam = CoreAdamW(model.parameters(), lr=0.01)
        optimizer = Float16OptimizerWithFloat16Params(
            ChainedOptimizer(model, {"adamw": adam}),
            model,
        )
        model.low.main_grad = torch.ones_like(model.low, dtype=torch.float32)
        model.fp32.main_grad = torch.ones_like(model.fp32)
        optimizer.step()
        optimizer.zero_grad()

        state_dict = optimizer.state_dict()

        self.assertEqual(set(state_dict["state"]), {"low", "fp32"})
        self.assertEqual(set(state_dict["state"]["low"]), {"exp_avg", "exp_avg_sq"})
        self.assertEqual(state_dict["param_groups"][0]["step"], 1)

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
        return_value=1,
    )
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
        return_value=0,
    )
    def test_adam_moments_muon_momentum_and_main_params_round_trip(
            self,
            mock_get_rank,
            mock_get_world_size,
            mock_barrier,
    ):
        """Round-trip both optimizer families and fp32 main weights.

        Feature: Mixed AdamW and Muon checkpoint state.
        Description: Save moments, momentum buffers, and main parameters together.
        Expectation: Every optimizer and main-parameter value is restored.
        """

        del mock_get_rank, mock_get_world_size, mock_barrier

        class _SplitModel(nn.Module):
            def __init__(self) -> None:
                """Register parameters assigned to separate optimizer families."""
                super().__init__()
                self.adam_weight = nn.Parameter(
                    torch.ones(2, dtype=torch.bfloat16)
                )
                self.muon_weight = nn.Parameter(
                    torch.ones((2, 2), dtype=torch.bfloat16)
                )

        model = _SplitModel()
        for name, parameter in model.named_parameters():
            parameter.model_name = name
            parameter.main_grad = None
        expected_adam_config = {
            "lr": 0.0123,
            "betas": (0.71, 0.82),
            "eps": 3.0e-7,
            "weight_decay": 0.045,
        }
        expected_muon_config = {
            "lr": 0.234,
            "momentum": (0.67, 0.67),
            "weight_decay": 0.056,
            "ns_steps": 3,
            "nesterov": False,
        }
        adam = CoreAdamW(
            [model.adam_weight],
            **expected_adam_config,
        )
        muon_state_owner = CoreMuon(
            [model.muon_weight],
            **expected_muon_config,
        )
        chained = ChainedOptimizer(
            model,
            {"adamw": adam, "muon": muon_state_owner},
            flatten=True,
        )
        optimizer = Float16OptimizerWithFloat16Params(chained, model)
        for parameter in model.parameters():
            parameter.main_grad = torch.ones_like(
                parameter,
                dtype=torch.float32,
            )
        optimizer.step()
        optimizer.zero_grad()
        state_dict = copy.deepcopy(optimizer.state_dict())
        _assert_serialized_adamw_muon_state(
            self,
            state_dict,
            expected_adam_config,
            expected_muon_config,
        )
        expected_main_params = copy.deepcopy(
            state_dict["_mixed_precision_optimizer"]["fp32_from_fp16_params"]
        )
        for leaf_optimizer in (adam, muon_state_owner):
            for parameter_state in leaf_optimizer.state.values():
                for state_value in parameter_state.values():
                    if isinstance(state_value, torch.Tensor):
                        state_value.zero_()
        adam.param_groups[0].update({
            "lr": 9.1,
            "betas": (0.11, 0.22),
            "eps": 8.0e-4,
            "weight_decay": 0.91,
        })
        muon_state_owner.param_groups[0].update({
            "lr": 8.2,
            "momentum": (0.19, 0.19),
            "weight_decay": 0.82,
            "ns_steps": 5,
            "nesterov": True,
        })
        with torch.no_grad():
            for main_param in optimizer.model_param_by_optimizer_param:
                main_param.zero_()

        with tempfile.TemporaryDirectory() as checkpoint_path:
            dcp_save(
                {"optimizer": state_dict},
                checkpoint_id=checkpoint_path,
                no_dist=True,
            )
            load_state = {"optimizer": optimizer.state_dict()}
            DistributedCheckpointer().load(checkpoint_path, load_state)

        optimizer.load_state_dict(load_state["optimizer"])
        _assert_restored_adamw_muon_state(
            self,
            model,
            adam,
            muon_state_owner,
            state_dict,
            expected_adam_config,
            expected_muon_config,
            expected_main_params,
        )


class TestOptimizerParameterDtypeValidation(unittest.TestCase):
    """Validate optimizer parameter dtype requirements before optimizer wrapping."""

    def test_fp16_parameters_require_fp32_main_params(self) -> None:
        """Reject FP16 parameters without an FP32 main copy.

        Feature: Optimizer update dtype validation after model initialization.
        Description: Validate an FP16 model with FP32 main parameters disabled.
        Expectation: Validation raises an error describing supported configurations.
        """
        model = nn.Linear(4, 4, bias=False).to(torch.float16)

        with self.assertRaisesRegex(ValueError, "fp32_main_params.*model_init_dtype"):
            _validate_optimize_dtype(model, fp32_main_params=False)

    def test_bf16_parameters_allow_native_optimizer_state(self) -> None:
        """Allow BF16 parameters without an FP32 main copy.

        Feature: Native BF16 optimizer update dtype.
        Description: Validate a BF16 dense parameter beside an FP32 Host parameter.
        Expectation: Neither parameter needs an FP32 main copy.
        """
        model = _MixedDtypeModel()
        _validate_optimize_dtype(model, fp32_main_params=False)

    def test_fp32_main_params_allows_low_precision_parameters(self) -> None:
        """Allow low-precision parameters when fp32 main params are enabled.

        Feature: Optimizer update dtype validation after model initialization.
        Description: Validate a bf16 model with fp32 main parameters enabled.
        Expectation: Validation accepts the model without changing its parameters.
        """
        model = nn.Linear(4, 4, bias=False).to(torch.bfloat16)

        _validate_optimize_dtype(model, fp32_main_params=True)

    def test_fp32_parameters_are_allowed(self) -> None:
        """Allow optimizer updates when model parameters are already fp32.

        Feature: Optimizer update dtype validation after model initialization.
        Description: Validate an fp32 model with fp32 main parameters disabled.
        Expectation: Validation accepts the model without requiring a main copy.
        """
        model = nn.Linear(4, 4, bias=False)

        _validate_optimize_dtype(model, fp32_main_params=False)


class TestMuonMainParamConstruction(unittest.TestCase):
    """Muon must rebuild identity-based caches after wrapper replacement."""

    def test_muon_wrapper_rebuilds_all_parameter_caches(self):
        """Rebuild Muon caches after replacing model parameters.

        Feature: Muon mixed-precision optimizer construction.
        Description: Build ordinary Muon first, then apply the outer wrapper.
        Expectation: Leaf groups and all HSDP grouping caches reference main params.
        """
        model = nn.Sequential(nn.Linear(4, 4, bias=False)).to(torch.bfloat16)
        old_parameter_ids = {id(parameter) for parameter in model.parameters()}
        inner_optimizer = Muon(
            muon_config={},
            adamw_config={},
            model=model,
        ).get_optimizer()
        original_leaf_parameters = _optimizer_parameters(inner_optimizer)
        self.assertEqual(
            {id(parameter) for parameter in original_leaf_parameters},
            old_parameter_ids,
        )

        built = Float16OptimizerWithFloat16Params(inner_optimizer, model)
        routed_parameters = _optimizer_parameters(built)
        muon_optimizer = built.optimizers_dict["muon"]
        cached_parameters = _muon_grouping_parameters(muon_optimizer)
        assignment_parameters = _muon_assignment_parameters(muon_optimizer)
        step_parameters = _muon_step_parameters(muon_optimizer)
        self.assertTrue(routed_parameters)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in routed_parameters))
        self.assertTrue(all(id(parameter) not in old_parameter_ids for parameter in routed_parameters))
        self.assertEqual(
            {id(parameter) for parameter in cached_parameters},
            {id(parameter) for parameter in routed_parameters},
        )
        self.assertEqual(
            {id(parameter) for parameter in assignment_parameters},
            {id(parameter) for parameter in routed_parameters},
        )
        self.assertEqual(
            {id(parameter) for parameter in step_parameters},
            {id(parameter) for parameter in routed_parameters},
        )


if __name__ == "__main__":
    unittest.main()
