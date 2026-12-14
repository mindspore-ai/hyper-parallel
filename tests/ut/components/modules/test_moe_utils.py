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
"""Unit tests for moe_utils: sync_and_update_expert_bias and MoEMonitorCallback.

Test IDs:
  Sync-01..08: sync_and_update_expert_bias (existing)
  LB-M01: MoEMonitorCallback iterates MoE layers and calls sync
  LB-M02: MoEMonitorCallback skips layers with enable_expert_bias=False
  LB-M04: MoEMonitorCallback.register attaches optimizer post-hook
  LB-M05: MoEMonitorCallback exposes mean aux_loss through last_mean_aux_loss
  LB-M06: MoEMonitorCallback handles multi-layer with different num_experts
"""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch  # pylint: disable=C0413

from hyper_parallel.core.activation_memory.api import checkpoint_wrapper, checkpoint_exclude_wrapper, swap_wrapper
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.components.modules.moe.moe_utils import sync_and_update_expert_bias
from hyper_parallel.core.fully_shard.hsdp_utils import GroupInfo  # pylint: disable=C0413

from tests.common.mark_utils import arg_mark

class TestSyncAndUpdateExpertBias(unittest.TestCase):
    """Test sync_and_update_expert_bias function."""

    def _make_moe_mock(self, tokens: list) -> MagicMock:
        """Create a mock MoE module with given tokens_per_expert values."""
        moe = MagicMock()
        del moe.expert_bias_update_groups
        del moe.expert_bias_update_rate
        moe.tokens_per_expert = torch.tensor(tokens, dtype=torch.float32)
        moe.update_expert_bias = MagicMock()
        return moe

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_no_sync_single_device(self):
        """Feature: Moe utils.
        Description: No group provided: should call moe.update_expert_bias directly.
        Expectation: No sync single device.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])

        sync_and_update_expert_bias(moe, lr=1e-3)

        moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_dp_group_sync_with_group_info(self):
        """Feature: MoE module compatibility.
        Description: DP group provided as GroupInfo: should sync then update.
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])
        dp_group = GroupInfo("dp_group", MagicMock(), 2)

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:

            sync_and_update_expert_bias(moe, lr=1e-3, dp_group=dp_group)

            mock_all_reduce.assert_called_once_with(moe.tokens_per_expert, group=dp_group.group)
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_dp_group_sync_with_process_group(self):
        """Feature: MoE module compatibility.
        Description: DP group provided as ProcessGroup: should sync with the raw group.
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])
        mock_pg = MagicMock(spec=torch.distributed.ProcessGroup)

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:

            sync_and_update_expert_bias(moe, lr=1e-3, dp_group=mock_pg)

            mock_all_reduce.assert_called_once_with(moe.tokens_per_expert, group=mock_pg)
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_group_wrapper_sync_updates_counts_before_bias(self):
        """Feature: MoE module compatibility.
        Description: A duck-typed group wrapper passes its raw group and updates stats in place.
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([1.0, 2.0, 3.0, 4.0])
        group = SimpleNamespace(group=object())
        moe.update_expert_bias.side_effect = lambda **_kwargs: torch.testing.assert_close(
            moe.tokens_per_expert, torch.tensor([2.0, 4.0, 6.0, 8.0]),
        )

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:
            mock_all_reduce.side_effect = lambda tensor, **_kwargs: tensor.mul_(2)
            sync_and_update_expert_bias(moe, dp_group=group)

        mock_all_reduce.assert_called_once_with(moe.tokens_per_expert, group=group.group)
        moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_tp_cp_dp_sync_all_groups(self):
        """Feature: MoE module compatibility.
        Description: All three groups provided: should sync in order TP, CP, DP.
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])
        tp_group = GroupInfo("tp_group", MagicMock(), 2)
        cp_group = GroupInfo("cp_group", MagicMock(), 2)
        dp_group = GroupInfo("dp_group", MagicMock(), 2)

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:

            sync_and_update_expert_bias(
                moe, lr=1e-3, tp_group=tp_group, cp_group=cp_group, dp_group=dp_group,
            )

            self.assertEqual(mock_all_reduce.call_count, 3)
            self.assertEqual(mock_all_reduce.call_args_list, [
                call(moe.tokens_per_expert, group=tp_group.group),
                call(moe.tokens_per_expert, group=cp_group.group),
                call(moe.tokens_per_expert, group=dp_group.group),
            ])
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_num_recomputations_passed(self):
        """Feature: Moe utils.
        Description: num_recomputations should be forwarded to moe.update_expert_bias.
        Expectation: Num recomputations passed.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])

        sync_and_update_expert_bias(moe, lr=1e-3, num_recomputations=2)

        moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=2)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_tp_only_sync(self):
        """Feature: MoE module compatibility.
        Description: TP group only: should sync once then update (TP+SP scenario).
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])
        tp_group = GroupInfo("tp_group", MagicMock(), 2)

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:

            sync_and_update_expert_bias(moe, lr=1e-3, tp_group=tp_group)

            mock_all_reduce.assert_called_once_with(moe.tokens_per_expert, group=tp_group.group)
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_cp_only_sync(self):
        """Feature: MoE module compatibility.
        Description: CP group only: should sync once then update.
        Expectation: Existing routing state and synchronization behavior are preserved.
        """
        moe = self._make_moe_mock([10.0, 20.0, 30.0, 40.0])
        cp_group = GroupInfo("cp_group", MagicMock(), 2)

        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_all_reduce:

            sync_and_update_expert_bias(moe, lr=1e-3, cp_group=cp_group)

            mock_all_reduce.assert_called_once_with(moe.tokens_per_expert, group=cp_group.group)
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)


class TestMoEMonitorCallback(unittest.TestCase):
    """Unit tests for MoEMonitorCallback (Layer 1+2 of the three-layer architecture)."""

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_wrapped_router_is_counted_once(self, mock_sync):
        """Feature: Moe utils.
        Description: Checkpointing leaves logical layer weights and bias-update count unchanged.
        Expectation: Wrapped router is counted once.
        """
        for wrap in (checkpoint_wrapper, checkpoint_exclude_wrapper, swap_wrapper):
            for wrap_parent in (False, True):
                with self.subTest(wrapper=wrap.__name__, wrap_parent=wrap_parent):
                    routers = [torch.nn.Identity(), torch.nn.Identity()]
                    for router, value in zip(routers, (1.2, 0.9)):
                        router.last_aux_loss = torch.tensor(value)
                        router.enable_expert_bias = True
                    model = torch.nn.ModuleList(routers)
                    if wrap_parent:
                        model = wrap(model)
                    else:
                        model[1] = wrap(routers[1])
                    monitor = MoEMonitorCallback(model)
                    torch.testing.assert_close(monitor.last_mean_aux_loss, torch.tensor(1.05))
                    mock_sync.reset_mock()
                    monitor.on_step_end()
                    mock_sync.assert_called_once()
                    self.assertEqual(mock_sync.call_args.args[0], routers)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_buffer_and_property_metrics_are_observable(self):
        """Feature: Moe utils.
        Description: Router metrics need not be stored in the module's instance dictionary.
        Expectation: Buffer and property metrics are observable.
        """
        class PropertyRouter(torch.nn.Identity):
            """Expose a buffer through the router metric protocol."""

            @property
            def last_aux_loss(self) -> torch.Tensor:
                """Return the latest router metric."""
                return self.aux_loss

        direct = torch.nn.Identity()
        direct.register_buffer("last_aux_loss", torch.tensor(1.2))
        indirect = PropertyRouter()
        indirect.register_buffer("aux_loss", torch.tensor(0.9))
        model = torch.nn.ModuleList([direct, checkpoint_wrapper(indirect)])
        monitor = MoEMonitorCallback(model)

        torch.testing.assert_close(monitor.last_mean_aux_loss, torch.tensor(1.05))

    def _make_model_with_moe_layers(self, num_layers: int = 2,
                                    num_experts_list: list = None,
                                    enable_expert_bias_list: list = None) -> MagicMock:
        """Create a mock model with MoE sub-modules.

        Args:
            num_layers: Number of MoE layers to create.
            num_experts_list: Optional per-layer num_experts (defaults to [4, 4]).
            enable_expert_bias_list: Optional per-layer enable_expert_bias flags.

        Returns:
            Mock model whose .modules() returns the configured MoE layers.
        """
        if num_experts_list is None:
            num_experts_list = [4] * num_layers
        if enable_expert_bias_list is None:
            enable_expert_bias_list = [True] * num_layers

        moe_layers = []
        for i in range(num_layers):
            moe = MagicMock(spec=torch.nn.Module)
            moe.training = True
            moe.enable_expert_bias = enable_expert_bias_list[i]
            moe.tokens_per_expert = torch.zeros(num_experts_list[i])
            moe.last_aux_loss = None
            moe.update_expert_bias = MagicMock()
            moe_layers.append(moe)

        model = MagicMock()
        model.modules.return_value = list(moe_layers)
        return model, moe_layers

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm01_iterates_moe_layers(self, mock_sync):
        """Feature: Moe utils.
        Description: LB-M01: on_step_end collects all active MoE layers and calls coalesced sync once.
        Expectation: All MoE layers are passed together to sync_and_update_expert_biases.
        """
        model, moe_layers = self._make_model_with_moe_layers(num_layers=3)
        callback = MoEMonitorCallback(model, lr=1e-3)

        callback.on_step_end()

        mock_sync.assert_called_once_with(
            moe_layers, lr=1e-3, tp_group=None, cp_group=None, dp_group=None,
            num_recomputations=1,
        )

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm02_skip_disabled_layers(self, mock_sync):
        """Feature: Moe utils.
        Description: LB-M02: Layers with enable_expert_bias=False are skipped.
        Expectation: Only enabled layers are passed to coalesced sync.
        """
        model, moe_layers = self._make_model_with_moe_layers(
            num_layers=3,
            enable_expert_bias_list=[True, False, True],
        )
        callback = MoEMonitorCallback(model, lr=1e-3)

        callback.on_step_end()

        mock_sync.assert_called_once()
        self.assertEqual(mock_sync.call_args.args[0], [moe_layers[0], moe_layers[2]])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm04_register_optimizer_hook(self):
        """Feature: Moe utils.
        Description: LB-M04: register() attaches optimizer post-hook, remove() detaches it.
        Expectation: Register optimizer hook.
        """
        model, _ = self._make_model_with_moe_layers(num_layers=1)
        callback = MoEMonitorCallback(model, lr=1e-3)

        optimizer = MagicMock()
        mock_handle = MagicMock()
        optimizer.register_step_post_hook.return_value = mock_handle

        callback.register(optimizer)

        optimizer.register_step_post_hook.assert_called_once()
        mock_handle.remove.assert_not_called()
        callback.on_step_end = MagicMock()
        hook = optimizer.register_step_post_hook.call_args.args[0]
        hook(optimizer, (), {})
        callback.on_step_end.assert_called_once_with()

        callback.remove()
        mock_handle.remove.assert_called_once()
        callback.remove()
        mock_handle.remove.assert_called_once()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm04b_register_raises_on_unsupported_optimizer(self):
        """Feature: Moe utils.
        Description: LB-M04b: register() raises RuntimeError if optimizer lacks post-hook.
        Expectation: Register raises on unsupported optimizer.
        """
        model, _ = self._make_model_with_moe_layers(num_layers=1)
        callback = MoEMonitorCallback(model, lr=1e-3)

        optimizer = MagicMock(spec=[])  # no register_step_post_hook attribute

        with self.assertRaises(RuntimeError):
            callback.register(optimizer)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm04c_reregister_replaces_existing_hook(self):
        """Feature: Moe utils.
        Description: LB-M04c: register() removes the previous hook before replacing it.
        Expectation: Reregister replaces existing hook.
        """
        model, _ = self._make_model_with_moe_layers(num_layers=1)
        callback = MoEMonitorCallback(model, lr=1e-3)
        first_optimizer = MagicMock()
        second_optimizer = MagicMock()
        first_handle = MagicMock()
        second_handle = MagicMock()
        first_optimizer.register_step_post_hook.return_value = first_handle
        second_optimizer.register_step_post_hook.return_value = second_handle

        callback.register(first_optimizer)
        callback.register(second_optimizer)

        first_handle.remove.assert_called_once()
        second_handle.remove.assert_not_called()
        callback.remove()
        first_handle.remove.assert_called_once()
        second_handle.remove.assert_called_once()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm04d_reregister_runs_callback_once_per_step(self):
        """Feature: Moe utils.
        Description: LB-M04d: repeated registration triggers one callback per optimizer step.
        Expectation: Reregister runs callback once per step.
        """
        model, _ = self._make_model_with_moe_layers(num_layers=1)
        callback = MoEMonitorCallback(model, lr=1e-3)
        callback.on_step_end = MagicMock()
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD(
            [parameter], lr=1e-3, foreach=False, fused=False
        )

        callback.register(optimizer)
        callback.register(optimizer)
        optimizer.step()

        callback.on_step_end.assert_called_once_with()
        callback.remove()

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm05_stores_mean_aux_loss(self, mock_sync):  # pylint: disable=W0613
        """Feature: Moe utils.
        Description: LB-M05: the monitor exposes the mean of the latest layer aux losses.
        Expectation: Stores mean aux loss.
        """
        model, moe_layers = self._make_model_with_moe_layers(num_layers=2)
        moe_layers[0].last_aux_loss = torch.tensor(0.1)
        moe_layers[1].last_aux_loss = torch.tensor(0.3)
        callback = MoEMonitorCallback(model, lr=1e-3)

        callback.on_step_end()

        self.assertIsInstance(callback.last_mean_aux_loss, torch.Tensor)
        torch.testing.assert_close(callback.last_mean_aux_loss, torch.tensor(0.2))

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm05b_no_aux_loss_stores_none(self, mock_sync):  # pylint: disable=W0613
        """Feature: Moe utils.
        Description: LB-M05b: last_mean_aux_loss is None when all layers have no aux_loss.
        Expectation: No aux loss stores none.
        """
        model, _ = self._make_model_with_moe_layers(num_layers=2)
        callback = MoEMonitorCallback(model, lr=1e-3)

        callback.on_step_end()

        self.assertIsNone(callback.last_mean_aux_loss)

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_aux_loss_available_with_bias_updates_disabled(self, mock_sync):
        """
        Feature: Auxiliary-loss logging.
        Description: Independent seq aux values remain observable when bias updates are disabled.
        Expectation: The mean is available and no bias synchronization occurs.
        """
        model, layers = self._make_model_with_moe_layers(enable_expert_bias_list=[False, False])
        layers[0].last_aux_loss = torch.tensor(1.0)
        layers[1].last_aux_loss = torch.tensor(1.5)
        callback = MoEMonitorCallback(model)
        callback.on_step_end()
        mock_sync.assert_not_called()
        self.assertEqual(callback.last_mean_aux_loss, 1.25)

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_aux_loss_passes_source_tensor_through_until_logging(self, mock_sync):
        """
        Feature: Unified eager and graph auxiliary-loss access.
        Description: Neither optimizer hooks nor the getter read device values as Python scalars.
        Expectation: The getter returns a scalar Tensor mirroring the stored
            values (grad state included) and omits missing losses.
        """
        model, layers = self._make_model_with_moe_layers(num_layers=1)
        layers[0].last_aux_loss = torch.tensor(1.25, requires_grad=True)
        callback = MoEMonitorCallback(model)
        with patch.object(torch.Tensor, "item", side_effect=RuntimeError("unexpected scalar read")):
            callback.on_step_end()
            metric = callback.last_mean_aux_loss
        mock_sync.assert_called_once()
        self.assertIsInstance(metric, torch.Tensor)
        self.assertEqual(metric.ndim, 0)
        self.assertEqual(metric.requires_grad, layers[0].last_aux_loss.requires_grad)
        torch.testing.assert_close(metric, torch.tensor(1.25))
        self.assertTrue(layers[0].last_aux_loss.requires_grad)
        layers[0].last_aux_loss = None
        self.assertIsNone(callback.last_mean_aux_loss)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm06_multi_layer_different_num_experts(self):
        """Feature: Moe utils.
        Description: LB-M06: Multi-layer with different num_experts are bucketed by shape and synced accurately.
        Expectation: Same-shape layers coalesce into one all_reduce; distinct shapes get separate all_reduces.
        """
        model, moe_layers = self._make_model_with_moe_layers(
            num_layers=3,
            num_experts_list=[4, 8, 4],
        )
        moe_layers[0].tokens_per_expert = torch.tensor([1., 2., 3., 4.])
        moe_layers[1].tokens_per_expert = torch.arange(8, dtype=torch.float32)
        moe_layers[2].tokens_per_expert = torch.tensor([4., 3., 2., 1.])
        dp_group = GroupInfo("dp_group", MagicMock(), 2)
        callback = MoEMonitorCallback(model, lr=1e-3, dp_group=dp_group)

        with patch(
            "hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce",
            side_effect=lambda tensor, group=None: tensor.mul_(2),
        ) as mock_reduce:
            callback.on_step_end()

        self.assertEqual(mock_reduce.call_count, 2)
        shapes = sorted(tuple(c.args[0].shape) for c in mock_reduce.call_args_list)
        self.assertEqual(shapes, [(2, 4), (8,)])
        torch.testing.assert_close(moe_layers[0].tokens_per_expert, torch.tensor([2., 4., 6., 8.]))
        torch.testing.assert_close(moe_layers[1].tokens_per_expert, torch.arange(8, dtype=torch.float32) * 2)
        torch.testing.assert_close(moe_layers[2].tokens_per_expert, torch.tensor([8., 6., 4., 2.]))
        for moe in moe_layers:
            moe.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_eval_frozen_and_global_aux_reset_on_step_end(self):
        """Feature: Coalesced bias sync guards and global_aux_loss reset.
        Description: Verify eval/frozen routers skip bias updates and clear counts while global_aux trackers reset.
        Expectation: Only active training routers reduce/update; all global_aux trackers reset unconditionally.
        """
        active = torch.nn.Identity()
        active.enable_expert_bias = True
        active.tokens_per_expert = torch.tensor([2, 0, 0, 0], dtype=torch.int64)
        active.update_expert_bias = MagicMock()

        eval_router = torch.nn.Identity().eval()
        eval_router.enable_expert_bias = True
        eval_router.tokens_per_expert = torch.tensor([3, 1, 0, 0], dtype=torch.int64)
        eval_router.update_expert_bias = MagicMock()

        frozen_router = torch.nn.Identity()
        frozen_router.enable_expert_bias = True
        frozen_router.frozen_expert_bias = True
        frozen_router.tokens_per_expert = torch.tensor([5, 0, 0, 0], dtype=torch.int64)
        frozen_router.update_expert_bias = MagicMock()

        global_router = torch.nn.Identity()
        global_router.enable_expert_bias = False
        global_router.reset_global_aux_loss_tracker = MagicMock()

        model = torch.nn.ModuleList([active, eval_router, frozen_router, checkpoint_wrapper(global_router)])
        dp_group = GroupInfo("dp_group", MagicMock(), 2)
        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as mock_reduce:
            MoEMonitorCallback(model, lr=1e-3, dp_group=dp_group).on_step_end()

        mock_reduce.assert_called_once_with(active.tokens_per_expert, group=dp_group.group)
        active.update_expert_bias.assert_called_once_with(lr=1e-3, num_recomputations=1)
        eval_router.update_expert_bias.assert_not_called()
        frozen_router.update_expert_bias.assert_not_called()
        self.assertEqual(eval_router.tokens_per_expert.count_nonzero(), 0)
        self.assertEqual(frozen_router.tokens_per_expert.count_nonzero(), 0)
        global_router.reset_global_aux_loss_tracker.assert_called_once_with()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_last_mean_aux_losses_by_type_aggregates_list_metrics(self):
        """Feature: Per-type auxiliary loss logging for list load-balancing configs.
        Description: Expose per-type aux loss dictionaries from wrapped and plain routers.
        Expectation: last_mean_aux_losses_by_type averages each loss type once per router.
        """
        router_a = torch.nn.Identity()
        router_a.last_aux_loss = torch.tensor(3.0)
        router_a.last_aux_losses = {
            "aux_loss": torch.tensor(1.0),
            "seq_aux_loss": torch.tensor(2.0),
        }
        router_b = torch.nn.Identity()
        router_b.last_aux_loss = torch.tensor(5.0)
        router_b.last_aux_losses = {
            "aux_loss": torch.tensor(3.0),
            "seq_aux_loss": torch.tensor(4.0),
            "global_aux_loss": torch.tensor(2.5),
        }
        model = torch.nn.ModuleList([router_a, checkpoint_wrapper(router_b)])
        cb = MoEMonitorCallback(model)
        means = cb.last_mean_aux_losses_by_type
        torch.testing.assert_close(means["aux_loss"], torch.tensor(2.0))
        torch.testing.assert_close(means["seq_aux_loss"], torch.tensor(3.0))
        torch.testing.assert_close(means["global_aux_loss"], torch.tensor(2.5))

    @patch("hyper_parallel.trainer.callbacks.moe_monitor_callback.sync_and_update_expert_biases")
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_lbm07_no_moe_layers_no_error(self, mock_sync):
        """Feature: Moe utils.
        Description: LB-M07: Model with no MoE layers does not trigger sync or error.
        Expectation: No moe layers no error.
        """
        model = MagicMock()
        model.modules.return_value = []
        callback = MoEMonitorCallback(model, lr=1e-3)

        callback.on_step_end()

        mock_sync.assert_not_called()


if __name__ == "__main__":
    unittest.main()
