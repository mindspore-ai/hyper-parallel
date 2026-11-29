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
"""Persistent-weight precision, all-gather lifetime, and floating resume contracts."""

import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel import DeviceMesh
from hyper_parallel.components.optim.mxfp8_parameters import prepare_mxfp8_optimizer
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.models.build_options import FSDP2Config
from tests.common.mark_utils import arg_mark
from tests.common.mxfp8_fixtures import MXFP8WeightModule, cpu_mxfp8_matmul


class _DelayedWork:
    """Populate the communication output only after the consumer waits."""

    def __init__(self, output: torch.Tensor, source: torch.Tensor) -> None:
        """Retain a destination without populating it before wait."""
        self.output, self.source, self.waited = output, source, False

    def wait(self) -> None:
        """Complete the delayed copy."""
        self.output.copy_(self.source)
        self.waited = True


class TestMXFP8Parameters(unittest.TestCase):
    """Exercise production optimizer/FSDP plumbing with mocked device and collectives."""

    def setUp(self) -> None:
        """Mock runtime discovery without initializing any real process group."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0))
        self.stack.enter_context(patch("hyper_parallel.core.optimizer.optimizer.dist.get_rank", return_value=0))
        self.stack.enter_context(patch("hyper_parallel.core.optimizer.optimizer.dist.get_world_size", return_value=2))
        self.stack.enter_context(patch("hyper_parallel.core.optimizer.optimizer.get_current_device",
                                       return_value=torch.device("cpu")))

    def _build(self, dtype=torch.bfloat16, *, main=True, shape=(128, 64), world_size=2, rank=0,
               param_dtype=None, optimizer_cls=AdamW, ordinary=False):
        module = MXFP8WeightModule(dtype, shape)
        if ordinary:
            module.bias = torch.nn.Parameter(torch.ones(shape[0], dtype=dtype))
        self.stack.enter_context(patch("torch.distributed.get_world_size", return_value=world_size))
        self.stack.enter_context(patch(
            "torch.distributed.get_process_group_ranks", return_value=list(range(world_size)),
        ))
        group = MagicMock(spec=torch.distributed.ProcessGroup)
        group.rank.return_value, group.size.return_value = rank, world_size
        self.stack.enter_context(patch.object(DeviceMesh, "get_group", return_value=group))
        self.stack.enter_context(patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh",
                                       return_value=torch.device("cpu")))
        self.stack.enter_context(patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=rank))
        self.stack.enter_context(patch("hyper_parallel.core.fully_shard.utils.get_group_local_rank", return_value=rank))
        mesh = DeviceMesh("cpu", list(range(world_size)), mesh_dim_names=("fsdp",), _init_backend=False)
        fully_shard(module, mesh=mesh, mp_policy=MixedPrecisionPolicy(param_dtype=param_dtype))
        state = module.hsdp_scheduler.hsdp_state
        state._init_mp_dtypes()  # pylint: disable=protected-access
        chain = ChainedOptimizer(module, {"optimizer": optimizer_cls(module.parameters(), lr=0.01)})
        optimizer = prepare_mxfp8_optimizer(chain, module, fp32_main_params=main)
        return module, optimizer, state.hsdp_params[0]

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_old_model_storage_is_freed_only_when_independent_master_exists(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Replacing BF16 frees its storage, while shared BF16/FP32 stays alive for updates.
        Expectation: Only replaced BF16/FP16 storage expires; retained update storage remains live.
        """
        install = HSDPParamV2.set_local_tensor_extension
        old_storages = []

        def _capture(owner, tensor):
            old_storages.append(StorageWeakRef(owner.sharded_param.to_local().untyped_storage()))
            install(owner, tensor)

        with patch.object(HSDPParamV2, "set_local_tensor_extension", _capture):
            for main, dtype in ((True, torch.bfloat16), (True, torch.float16),
                                (True, torch.float32), (False, torch.bfloat16)):
                with self.subTest(main=main, dtype=dtype):
                    module, optimizer, _ = self._build(dtype, main=main)
                    self.assertEqual(old_storages[-1].expired(), main and dtype != torch.float32)
                    self.assertIs(module.weight.main_param, optimizer.optimizer_param_by_model_param[module.weight])

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_muon_updates_floating_shard_then_refreshes_quantized_weights(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Newton-Schulz and cached Muon layouts must use retained floating parameters.
        Expectation: Muon changes the floating source and MXFP8 reflects its BF16 conversion.
        """
        module, optimizer, owner = self._build(optimizer_cls=Muon, world_size=1)
        update = optimizer.optimizer_param_by_model_param[module.weight]
        before = update.to_local().clone()
        module.weight.main_grad = owner.to_sharded_dtensor(torch.ones_like(before))
        optimizer.step()
        self.assertFalse(torch.equal(update.to_local(), before))
        torch.testing.assert_close(
            module.weight.to_local().row_data, update.to_local().bfloat16().float(), rtol=0, atol=0,
        )

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_unselected_parameter_keeps_dtype_policy_and_no_gradient_skips_refresh(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Ordinary parameters still update; unchanged low weights need no quantization.
        Expectation: Ordinary weights update without requantizing unchanged MXFP8 weights.
        """
        module, optimizer, _ = self._build(main=False, ordinary=True, param_dtype=torch.float32)
        owners = module.hsdp_scheduler.hsdp_state.hsdp_params
        ordinary = next(owner for owner in owners if owner.sharded_param is module.bias)
        self.assertFalse(ordinary.uses_fsdp_extension)
        self.assertEqual(ordinary.all_gather_inputs[0].dtype, torch.float32)
        calls = len(module.quantizer.npu_ops.inputs)
        before = module.bias.to_local().clone()
        module.bias.main_grad = ordinary.to_sharded_dtensor(torch.ones_like(before))
        optimizer.step()
        self.assertFalse(torch.equal(before, module.bias.to_local()))
        self.assertEqual(len(module.quantizer.npu_ops.inputs), calls)
        optimizer.zero_grad()
        self.assertIsNone(module.bias.main_grad)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_five_precision_combinations_update_float_and_reuse_quantized_storage(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: All valid policies retain their update dtype and refresh stable low buffers.
        Expectation: All five policies preserve update precision and reuse each destination buffer.
        """
        for main, dtype in ((True, torch.float32), (True, torch.bfloat16), (True, torch.float16),
                            (False, torch.float32), (False, torch.bfloat16)):
            with self.subTest(main=main, dtype=dtype):
                module, optimizer, owner = self._build(dtype, main=main)
                model_param = module.weight
                update = optimizer.optimizer_param_by_model_param[model_param]
                expected_dtype = torch.float32 if main else dtype
                self.assertEqual(update.dtype, expected_dtype)
                self.assertIsNot(update, model_param)
                local = model_param.to_local()
                pointers = [getattr(local, key).data_ptr()
                            for key in ("row_data", "row_scale", "col_data", "col_scale")]
                before = update.to_local().clone()
                model_param.main_grad = owner.to_sharded_dtensor(torch.ones_like(before))
                optimizer.step()
                self.assertFalse(torch.equal(before, update.to_local()))
                self.assertEqual(pointers, [getattr(local, key).data_ptr()
                                           for key in ("row_data", "row_scale", "col_data", "col_scale")])
                torch.testing.assert_close(local.row_data, update.to_local().bfloat16().float(), rtol=0, atol=0)
                self.assertEqual(module.quantizer.npu_ops.inputs[-1].dtype, torch.bfloat16)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_all_payloads_wait_before_rebuild_and_prefetch_is_idempotent(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Scales with a different dtype are gathered and awaited alongside data.
        Expectation: All four works finish before use; repeated prefetch retains one full parameter.
        """
        _, _, owner = self._build(param_dtype=torch.float16)
        inputs = owner.all_gather_inputs
        works = []

        def _gather(output, source, **kwargs):
            del kwargs
            work = _DelayedWork(output, torch.cat((source, source)))
            works.append(work)
            return work

        with patch("hyper_parallel.core.fully_shard.hsdp_param.dist.all_gather_into_tensor", side_effect=_gather):
            owner.unshard(async_op=True)
            owner.unshard(async_op=True)
            self.assertEqual(len(works), 4)
            self.assertFalse(any(work.waited for work in works))
            owner.wait_for_unshard()
            self.assertTrue(all(work.waited for work in works))
            full = owner.unsharded_param
            self.assertEqual(tuple(full.shape), (128, 64))
            self.assertEqual(full.row_data.dtype, inputs[0].dtype)
            self.assertEqual(full.row_scale.dtype, torch.uint8)
            self.assertEqual(full.col_scale.shape, (2, 64, 2))
            owner.to_sharded()
            self.assertTrue(all(buffer.untyped_storage().size() == 0 for buffer in owner.unsharded_param_buffers))
            self.assertGreater(owner.sharded_param.to_local().row_data.untyped_storage().size(), 0)
            owner.unshard(async_op=True)
            owner.wait_for_unshard()
            self.assertIs(owner.unsharded_param, full)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_checkpoint_preserves_float_model_and_exact_master_then_rebuilds(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: FP16 export rounds directly from FP32; resume quantizes the restored FP32 master.
        Expectation: Export retains FP16 rounding and restored MXFP8 comes from exact FP32 masters.
        """
        module, optimizer, _ = self._build(torch.float16)
        update = optimizer.optimizer_param_by_model_param[module.weight]
        with torch.no_grad():
            update.to_local().fill_(1.00395)
        optimizer._copy_main_params_to_model_params()  # pylint: disable=protected-access
        expected_low = module.weight.to_local().row_data.clone()
        saved = build_staged_state_dict({"model": module.state_dict(), "optimizer": optimizer.state_dict()})
        model_state, optimizer_state = saved["model"], saved["optimizer"]
        self.assertEqual(model_state["weight"].dtype, torch.float16)
        self.assertNotIsInstance(model_state["weight"].to_local(), MXFP8Tensor)
        torch.testing.assert_close(model_state["weight"].to_local(), update.to_local().half(), rtol=0, atol=0)
        with torch.no_grad():
            update.to_local().zero_()
        module.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)
        torch.testing.assert_close(module.weight.to_local().row_data, expected_low, rtol=0, atol=0)
        torch.testing.assert_close(update.to_local(), torch.full_like(update.to_local(), 1.00395), rtol=0, atol=0)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_shared_weights_are_saved_in_model_without_extra_master_entries(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Adding a low representation does not change the floating checkpoint schema.
        Expectation: The original floating model schema remains unchanged without duplicate masters.
        """
        for main, dtype in ((True, torch.float32), (False, torch.float32), (False, torch.bfloat16)):
            with self.subTest(main=main, dtype=dtype):
                module, optimizer, _ = self._build(dtype, main=main)
                self.assertEqual(module.state_dict()["weight"].dtype, dtype)
                saved = optimizer.state_dict()
                if main:
                    self.assertEqual(saved["_mixed_precision_optimizer"]["fp32_from_fp16_params"], {})
                else:
                    self.assertNotIn("_mixed_precision_optimizer", saved)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_float_checkpoint_load_updates_retained_source_and_valid_zeros_quantize(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Full/local floating checkpoints update the retained source, including all-zero weights.
        Expectation: Full and local checkpoints update the source; valid zeros are quantized.
        """
        module, optimizer, _ = self._build(torch.float32, main=False)
        update = optimizer.optimizer_param_by_model_param[module.weight].to_local()
        initial_calls = len(module.quantizer.npu_ops.inputs)
        module.load_state_dict({"weight": torch.zeros(128, 64)})
        torch.testing.assert_close(update, torch.zeros_like(update), rtol=0, atol=0)
        self.assertGreater(len(module.quantizer.npu_ops.inputs), initial_calls)
        module.load_state_dict({"weight": torch.ones_like(update)})
        torch.testing.assert_close(update, torch.ones_like(update), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "assign=False"):
            module.load_state_dict(module.state_dict(), assign=True)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_empty_expert_shard_skips_quantization_but_gathers_padding(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Ranks beyond the expert count keep zero valid experts and all four collectives.
        Expectation: Empty ranks skip native kernels and still supply four padded collective inputs.
        """
        module, _, owner = self._build(shape=(1, 64, 64), world_size=2, rank=1)
        self.assertEqual(module.weight.to_local().numel(), 0)
        self.assertEqual(module.quantizer.npu_ops.inputs, [])
        self.assertEqual([tensor.numel() for tensor in owner.all_gather_inputs], [4096, 128, 4096, 128])
        self.assertTrue(all(torch.count_nonzero(tensor.float()) == 0 for tensor in owner.all_gather_inputs))

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_persistent_compute_views_do_not_quantize_or_free_owner_storage(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Forward directional cleanup operates on disposable views of persistent storage.
        Expectation: Disposable directions and transpose views keep persistent storage alive.
        """
        module, _, _ = self._build()
        local = module.weight.to_local()
        calls = len(module.quantizer.npu_ops.inputs)
        view = module.quantizer.quantize_weight(local, rowwise=True, colwise=True)
        view.update_usage(rowwise=False, colwise=False)
        self.assertTrue(local.is_rowwise() and local.is_colwise())
        self.assertEqual(len(module.quantizer.npu_ops.inputs), calls)
        transposed = local.transpose(-2, -1)
        torch.testing.assert_close(transposed.row_data, local.col_data.transpose(-2, -1), rtol=0, atol=0)
        self.assertEqual(tuple(transposed.row_scale.shape), (64, 1, 2))
        self.assertEqual(transposed.row_data.data_ptr(), local.col_data.data_ptr())
        self.assertEqual(transposed.row_scale.data_ptr(), local.col_scale.data_ptr())

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_configuration_is_opt_in_and_rejects_unimplemented_storage_routes(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Invalid combinations fail before model construction and parameter replacement.
        Expectation: Defaults stay unchanged and unsupported combinations raise explicit errors.
        """
        self.assertFalse(FSDP2Config().mxfp8_param_gather)
        for options in ({"mxfp8_param_gather": "yes"},
                        {"mxfp8_param_gather": True, "comm_fusion": True},
                        {"mxfp8_param_gather": True, "enable_offload": True}):
            with self.subTest(options=options), self.assertRaises((TypeError, ValueError)):
                FSDP2Config(**options)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_three_dimensional_expert_projection_reuses_weight_and_backpropagates(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Exercise the production expert projection and its transposed persistent storage.
        Expectation: Grouped output matches the reference and backward reaches the floating update.
        """
        module, optimizer, _ = self._build(world_size=1, shape=(3, 128, 64))
        inputs = torch.linspace(-1, 1, 256).reshape(4, 64).bfloat16().requires_grad_()
        counts = torch.tensor([2, 0, 2])
        output = module(inputs, counts)
        weights = optimizer.optimizer_param_by_model_param[module.weight].to_local().bfloat16()
        expected = torch.cat([activations.float() @ weight.float().t()
                              for activations, weight in zip(inputs.split(counts.tolist()), weights)]).bfloat16()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.float().square().mean().backward()
        optimizer.step()
        update = optimizer.optimizer_param_by_model_param[module.weight].to_local()
        torch.testing.assert_close(module.weight.to_local().row_data, update.bfloat16().float(), rtol=0, atol=0)

    @arg_mark(
        plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential",
    )
    def test_real_forward_backward_and_resume_first_loss_are_identical(self) -> None:
        """
        Feature: Persistent MXFP8 weights with FSDP.
        Description: Run scheduler hooks, gradients, optimizer updates, and checkpoint resume with CPU kernels.
        Expectation: The restored first loss is exactly equal to the uninterrupted loss.
        """
        module, optimizer, _ = self._build(world_size=1)
        inputs = torch.linspace(-1, 1, 4 * 64).reshape(4, 64).bfloat16().requires_grad_()
        with patch("hyper_parallel.components.quantization.functional.mxfp8_linear_func.mxfp8_matmul",
                   side_effect=cpu_mxfp8_matmul):
            for _ in range(2):
                loss = module(inputs).float().square().mean()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            saved = build_staged_state_dict({"model": module.state_dict(), "optimizer": optimizer.state_dict()})
            expected_loss = module(inputs).float().square().mean()
            expected = expected_loss.detach()
            expected_loss.backward()
            optimizer.zero_grad()
            module.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            actual = module(inputs).float().square().mean().detach()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
