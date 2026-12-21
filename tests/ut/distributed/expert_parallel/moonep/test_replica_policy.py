# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the two execution adapters on the same physical placement."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import expert_parameters as ep


class TestReplicaPolicy(unittest.TestCase):
    def test_cold_exchange_fences_only_the_first_packet(self):
        history = []
        resources = SimpleNamespace(first_weight_exchange_complete=False)
        binding = SimpleNamespace(group=object(), weight_group=object(), runtime=SimpleNamespace(resources=resources))
        plan = SimpleNamespace(weight_recv=[0, 1], weight_send=[0, 0])
        packed = SimpleNamespace(device=SimpleNamespace(type="npu"))
        stream = Mock()
        stream.synchronize.side_effect = lambda: history.append("join")
        with patch.object(ep.torch, "npu", create=True) as npu, patch.object(ep.dist, "all_to_all_single") as exchange:
            npu.current_stream.return_value = stream
            exchange.side_effect = lambda *args, **kwargs: history.append("exchange")
            for _ in range(2):
                ep._exchange_mxfp8_rows(binding, plan, packed, object())
            self.assertEqual(history, ["join", "exchange", "join", "exchange"])
            resources.first_weight_exchange_complete = False
            binding.weight_group = binding.group
            ep._exchange_mxfp8_rows(binding, plan, packed, object())
            self.assertFalse(resources.first_weight_exchange_complete)
            self.assertEqual(history[-2:], ["exchange", "exchange"])

    def test_nf_layout_and_replay_lease(self):
        resources = object.__new__(ep.CollectiveExpertParameterResources)
        resources.layout = ep.NF_LAYOUT
        resources.stream = None
        home = (torch.ones(2, 64, 128), torch.ones(2, 128, 64))
        lease = ep._WeightLease(ep._WeightTableSlot(*home), *home, ready=None)
        executor = SimpleNamespace(cache_backward_weights=True)
        plan = SimpleNamespace(active_experts=3)
        q = Mock()
        q.quantize.side_effect = [
            SimpleNamespace(dtype=torch.bfloat16, row_data=i, row_scale=i+1, col_data=i+2, col_scale=i+3)
            for i in (0, 4)]
        resources.exchange_mxfp8_axis = Mock(side_effect=lambda _e, _p, data, _s: data)
        with patch.object(ep, 'MXFP8Quantizer', return_value=q):
            resources.prefetch_mxfp8_axis(executor, plan, lease, backward=False)
            self.assertEqual(resources.exchange_mxfp8_axis.call_args.args[-1], 3)
            self.assertEqual(q.quantize.call_args_list[0].args[0].shape, (2, 128, 64))
            cached = resources.restore_mxfp8_axes(lease.mx_axes["col"], lease.mx_axes["row"], ep.NF_LAYOUT)
            for bwd in (False, True):
                resources.prefetch_mxfp8_axis(executor, plan, cached, backward=bwd)
            self.assertEqual(cached.mx_axes[ep.NF_LAYOUT.axis(False)][0], (0, 1, 4, 5))
            self.assertEqual(cached.mx_axes[ep.NF_LAYOUT.axis(True)][0], (2, 3, 6, 7))
            resources.exchange_mxfp8_axis.assert_called_once()
