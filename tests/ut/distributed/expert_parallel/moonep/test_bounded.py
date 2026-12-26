# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Current-count routing, physical identities and sparse gradient schedules."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing import bounded
from hyper_parallel.distributed.expert_parallel.moonep.runtime import CollectiveExpertBinding


def _reference_k64(replica, rank, ids, order, table, mega):
    """Render each source's actual quotas, including multi-destination experts."""
    ranks, size = table.shape
    h = replica.home_count
    width = size // ranks
    logical = np.full(size, ranks * h, dtype=np.int64)
    home = np.arange(ranks * h)
    logical[width * (home // h) + home % h] = home
    next_slot = [h] * ranks
    for dst, expert in replica.guest_sources:
        logical[width * dst + next_slot[dst]] = expert
        next_slot[dst] += 1
    # Stable source order within a logical expert, home prefix then guests.
    slots = np.arange(size)
    sequence = np.lexsort((slots % width >= h, logical))
    packed = bounded.upload(np.stack((table[rank, sequence], sequence)), ids.device)
    labels = torch.repeat_interleave(packed[1], packed[0], output_size=ids.numel())
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, labels.int())
    return mega.bind_physical_ids(replica, virtual.view_as(ids))


class TestBounded(unittest.TestCase):
    def test_native_vote_matches_logical_histogram(self):
        binding = SimpleNamespace(device_route_token_bound=2, experts=4, ranks=1, group=None)
        for rows, tokens in (([[3, 0], [1, 3]], 2), ([[1, 1]], -1), ([[1, 0]] * 3, -1), ([], 0)):
            ids = torch.tensor(rows, dtype=torch.int32).view(-1, 2)
            packet, work = bounded._submit_packet(binding, ids, native=True)
            self.assertIsNone(work)
            self.assertEqual(packet.dtype, torch.int32)
            self.assertEqual(packet[0, :3].tolist(), [0, tokens, 0])
            self.assertEqual(packet[0, 3:].tolist(), torch.bincount(ids.flatten(), minlength=4).tolist())

    def test_publication_and_sort_order(self):
        ids = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
        events = []
        stream = SimpleNamespace(wait_event=lambda event: events.append(event))
        binding = SimpleNamespace(device_route_token_bound=2, experts=2, ranks=2, rank=0, group=None)
        result = SimpleNamespace(copies_by_rank=torch.full((2, 1), -1, dtype=torch.int32),
                                 dispatch_counts=torch.tensor([[2, 0, 2, 0]] * 2, dtype=torch.int32))

        def submit(packet, *args, **kwargs):
            events.append("gather")
            return packet.repeat(2, 1), SimpleNamespace(wait=lambda: events.append("join"))

        def sort(values, experts):
            events.append("sort")
            return values.argsort(stable=True)

        planner = SimpleNamespace(plan=lambda *args: result, requires_status_check=lambda _: False)
        with patch("torch.npu.current_stream", return_value=stream), patch.object(
                bounded, "gather_route_counts", submit), patch.object(bounded, "prepare_entry_order", sort):
            slots, row, valid, order = bounded.device_k64(binding, ids, planner, "published")
            actual = bounded.device_ids(ids, slots, row, torch.arange(2).view(2, 1),
                                        bounded.device_slot_priority(ids.device, 2, 1, 1), order)
        self.assertTrue(valid)
        self.assertEqual(events, ["published", "gather", "sort", "join"])
        self.assertTrue(torch.equal(actual, ids * 2))

    def test_nf_rejects_megamoe_planners_before_runtime_setup(self):
        from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService

        for planner in ("moonep", "k64", "k64_peer"):
            with self.subTest(planner=planner), self.assertRaisesRegex(ValueError, "HyperParallel planner"):
                MoonEPExecutionService([SimpleNamespace(replica_planner=planner)], use_megamoe=False)

    def test_no_placement_stops_before_weight_access(self):
        ids = torch.tensor([[0, 1]], dtype=torch.int32)
        packet = torch.tensor([[1, 1, 2], [1, 1, 2]], dtype=torch.int32)
        planner = SimpleNamespace(plan=lambda *_: SimpleNamespace(status=torch.tensor(1)),
                                  requires_status_check=lambda _: True)
        with patch.object(bounded, "_submit_packet", return_value=(packet, None)), self.assertRaisesRegex(
                RuntimeError, "no K64 placement"):
            bounded.device_k64(SimpleNamespace(rank=0, experts=2), ids, planner)
        with self.assertRaisesRegex(RuntimeError, "no K64 placement"):
            bounded.compact_k64(packet[:, :2].numpy(), np.array([[-2], [-1]]), np.zeros((2, 4)), 1.)

    def test_large_device_ids_skip_duplicate_ends_and_preserve_order(self):
        home = torch.arange(4, dtype=torch.int32).view(2, 2)
        slots = torch.tensor([[3, -1], [1, -1]], dtype=torch.int32)
        priority = bounded.device_slot_priority(home.device, 2, 2, 2)
        # Logical order [1, 3] has leading, interior and trailing zero quotas.
        for size in (8191, 8192, 12288):
            ids = torch.tensor([[3, 1]], dtype=torch.int32).expand(size, 2).contiguous()
            row = torch.tensor([0, size - 1, size - 2, 0, 0, 2, 1, 0], dtype=torch.int32)
            result = bounded.device_ids(ids, slots, row, home, priority)
            expected = torch.tensor([[2, 1]], dtype=torch.int32).expand(size, 2).clone()
            expected[:2, 0] = 5
            expected[-1, 1] = 6
            self.assertTrue(torch.equal(expected, result))
            gathered = bounded.device_ids(ids, slots, row, home, priority, gather=True)
            self.assertTrue(torch.equal(expected, gathered))

    def test_gather_physical_ids_preserves_source_order(self):
        """Irregular order and repeated quotas must keep each token's assignment."""
        slots = torch.tensor([[2], [0]], dtype=torch.int32)
        home = torch.arange(4, dtype=torch.int32).view(2, 2)
        priority = bounded.device_slot_priority(home.device, 2, 2, 1)
        ids = torch.tensor([[0, 2], [2, 3], [0, 1], [2, 0]], dtype=torch.int32)
        row = torch.tensor([2, 1, 2, 1, 1, 1], dtype=torch.int32)
        order = bounded.prepare_entry_order(ids.flatten(), home.numel())
        baseline = bounded.device_ids(ids, slots, row, home, priority, order)
        gathered = bounded.device_ids(ids, slots, row, home, priority, order, gather=True)
        self.assertTrue(torch.equal(baseline, gathered))
        self.assertEqual(gathered.dtype, torch.int32)

    def test_cap_and_minimal_moves(self):
        counts = np.full((8, 16), 3, dtype=np.int64)
        self.assertEqual(bounded.allocate(counts, 1.)[1], ())
        counts[:, 0] += 2
        counts[:, 2] -= 2
        allocation, guests = bounded.allocate(counts, 1.2)
        self.assertEqual(len(guests), 1)
        self.assertEqual(int(allocation.sum(0).max()), 58)
        self.assertEqual(int(allocation[0, 1]), 6)
        self.assertFalse(bounded.allocate(counts, 1.5)[1])

    def test_extreme_and_random_counts(self):
        rng = np.random.default_rng(383)
        counts = np.zeros((8, 16), dtype=np.int64)
        counts[:, [0, 2, 3, 4, 6, 8]] = 4096
        for sample in [counts, np.zeros_like(counts), *rng.integers(0, 4097, (150, 8, 16))]:
            for factor in (1., 1.2, 1.3, 1.5):
                alloc, guests = bounded.allocate(sample, factor)
                np.testing.assert_array_equal(alloc.sum(1), sample.sum(0))
                self.assertLessEqual(alloc.sum(0).max(), math.ceil(sample.sum() * factor / 8))
                self.assertLessEqual(max([sum(d == r for d, _ in guests) for r in range(8)]), 2)

    def test_transport_agreement(self):
        rng = torch.Generator().manual_seed(102)
        ids = [torch.rand(11*r, 16, generator=rng).topk(6).indices for r in range(8)]
        for x in ids:
            x[:] = torch.tensor([0, 2, 3, 4, 6, 8])
        counts = np.stack([torch.bincount(x.flatten(), minlength=16).numpy() for x in ids])
        mega = SimpleNamespace(bind_physical_ids=lambda _, x: x)
        for factor in (1., 1.3, 4.):
            allocation, guests = bounded.allocate(counts, factor)
            inverse = torch.full((32,), -1)
            for e in range(16):
                inverse[4*(e//2)+e%2] = e
            dst_slots = [2]*8
            for d, e in guests:
                inverse[4*d+dst_slots[d]] = int(e)
                dst_slots[d] += 1
            plans, wires = [], []
            for r, x in enumerate(ids):
                order = torch.argsort(x.flatten(), stable=True)
                replica = bounded.replica_plan(guests, r, x.device)
                args = (replica, r, x, order, counts, allocation)
                physical = bounded.bind_current(*args, mega)
                self.assertTrue(torch.equal(inverse[physical.long()], x))
                plan = bounded.bind_current(*args, None)
                plans.append(plan)
                wire = physical.flatten()[plan.dispatch_order]
                wires.append(wire.split(plan.token_send))
                self.assertTrue(torch.equal(wire[plan.unpermute_indices.long()], physical.flatten()))
            for dst, plan in enumerate(plans):
                self.assertEqual(plan.weight_recv, [other.weight_send[dst] for other in plans])
                self.assertEqual(plan.token_recv, [other.token_send[dst] for other in plans])
                recv = torch.cat([w[dst] for w in wires])[plan.sort_order]
                expected = torch.repeat_interleave(torch.arange(plan.active_experts)+4*dst,
                                                    torch.tensor(plan.group_counts))
                self.assertTrue(torch.equal(recv, expected))
                self.assertEqual(len(recv), allocation[:, dst].sum())

    def test_bounds_and_options(self):
        kwargs = dict(ep_group=None, ep_size=8, num_experts=16, top_k=6, replica_capacity=2,
                      precision='mxfp8', device_route_token_bound=4096, placement_policy='bounded',
                      cache_backward_weights=True, device_route_receive_factor=1.3)
        with patch.object(torch.distributed, 'get_rank', return_value=0):
            CollectiveExpertBinding(None, None, **kwargs)
            for planner, transport in (("host", "hccl"), ("moonep", "hccl"), ("moonep", "peer")):
                binding = CollectiveExpertBinding(None, None, **{
                    **kwargs, "replica_planner": planner, "weight_transport": transport,
                    "cache_backward_weights": False,
                })
                self.assertFalse(binding.cache_backward_weights)
            for invalid in (dict(replica_capacity=1), dict(cache_backward_weights=1),
                            dict(device_route_receive_factor=float('nan')), dict(device_route_receive_factor=0.9),
                            dict(device_route_receive_factor=True)):
                with self.assertRaises(ValueError):
                    CollectiveExpertBinding(None, None, **{**kwargs, **invalid})

    def test_invalid_ids_and_extent(self):
        binding = SimpleNamespace(group=None, device_route_token_bound=1)
        with patch.object(bounded, 'gather_route_counts', side_effect=lambda x,*a,**k: (x.repeat(8, 1), None)):
            for row in ([0, 0, 2, 3, 4, 5], [-1, 1, 2, 3, 4, 5], [16, 1, 2, 3, 4, 5]):
                with self.assertRaises(RuntimeError):
                    bounded.current_counts(binding, torch.tensor([row]))
            with self.assertRaises(RuntimeError):
                bounded.current_counts(binding, torch.arange(12).reshape(2, 6))

    def test_physical_ids_preserve_exact_source_ordinals(self):
        rng = np.random.default_rng(923)
        mega = SimpleNamespace(bind_physical_ids=lambda _, x: x)
        for _ in range(12):
            choices = [torch.from_numpy(rng.random((13*r, 16))).topk(6).indices for r in range(8)]
            for x in choices:
                x[:len(x)//2] = torch.tensor([0, 1, 2, 4, 8, 10])
            counts = np.stack([torch.bincount(x.flatten(), minlength=16).numpy() for x in choices])
            allocation, guests = bounded.allocate(counts, 1.3)
            slots = [[2*r, 2*r+1] + [e for d, e in guests if d == r] for r in range(8)]
            for rank, ids in enumerate(choices):
                plan = bounded.replica_plan(guests, rank, ids.device)
                order = torch.argsort(ids.flatten(), stable=True)
                actual = bounded.bind_current(plan, rank, ids, order, counts, allocation, mega)
                ordinal = counts[:rank].sum(0)
                expected = []
                for e in ids.flatten().tolist():
                    dest = int(np.searchsorted(allocation[e].cumsum(), ordinal[e], side='right'))
                    expected.append(4*dest + slots[dest].index(e))
                    ordinal[e] += 1
                self.assertEqual(actual.flatten().tolist(), expected)

    def test_sparse_gradient_merge_matches_ordered_fp32_sum(self):
        from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
        for policy in ("bounded", "balanced"):
            with self.subTest(policy=policy):
                binding = SimpleNamespace(placement_policy=policy, cache_backward_weights=policy == "balanced")
                owner = SimpleNamespace(_local=lambda x: x, execution_binding=binding)
                self._check_sparse_merge(owner, MoonEPGroupedExperts._merge_replica_gradients)

    def _check_sparse_merge(self, owner, merge):
        for slots in ((), (1,), (0, 0), (1, 0)):
            plan = SimpleNamespace(send_ids=torch.tensor(slots, dtype=torch.long), send_slots=slots)
            delivery = SimpleNamespace(plan=plan, home=True)
            for dtype in (torch.bfloat16, torch.float32):
                value = torch.nn.Parameter(torch.randn(2, 13, 7, dtype=torch.bfloat16))
                value.grad = torch.randn_like(value)
                updates = torch.randn(len(slots), 7, 13, dtype=dtype)
                expected = value.grad.float().clone()
                for index, slot in enumerate(slots):
                    expected[slot].add_(updates[index].mT.float())
                layouts = ((SimpleNamespace(unsharded_param=value), True),)
                delivery.replicas = (updates, updates)
                received = torch.cat((updates.flatten(1), updates.flatten(1)), dim=1)
                merge(owner, layouts, delivery, received, None)
                self.assertTrue(torch.equal(value.grad, expected.to(value.dtype)))

    def test_soft_target_and_k64_cuts(self):
        counts = np.full((8, 16), 1536, dtype=np.int64)
        counts[:, 0] += 768
        counts[:, 6] -= 768
        before, guests = bounded.allocate(counts, 1.3)
        self.assertFalse(guests)
        after, guests = bounded.allocate(counts, 1.3, 1.1)
        self.assertEqual(guests, ((3, 0),))
        self.assertEqual(after[0, 0] % 64, 0)
        self.assertLess(after.sum(0).max(), before.sum(0).max())
        np.testing.assert_array_equal(after.sum(1), counts.sum(0))

    def test_k64_holes_and_source_order(self):
        # Last guest slots, different source ranks and a destination with two
        # guests in reverse owner order. Verify the wire order after compaction.
        copies = np.full((8, 2), -1)
        copies[1] = [6, 0]
        copies[2, 1] = 0
        table = np.zeros((8, 32), dtype=np.int64)
        table[:, 0] = 4
        table[:, 6] = 2
        table[:, 7] = 1
        table[:, 11] = 1
        counts = np.zeros((8, 16), dtype=np.int64)
        counts[:, 0], counts[:, 6] = 6, 2
        guests, compact = bounded.compact_k64(counts, copies, table, 4)
        self.assertEqual(guests, ((1, 0), (1, 6), (2, 0)))
        ids = torch.tensor([[0, 6, 0, 0], [0, 6, 0, 0]])
        mega = SimpleNamespace(bind_physical_ids=lambda _, physical: physical)
        for rank in range(8):
            plan = bounded.replica_plan(guests, rank, ids.device)
            args = (plan, rank, ids, ids.flatten().argsort(stable=True), compact)
            physical = _reference_k64(*args, mega)
            self.assertEqual(physical.flatten().tolist(), [0, 7, 0, 0, 0, 7, 6, 10])
            self.assertEqual(compact[rank].reshape(8, 4).sum(1).tolist(), [4, 3, 1, 0, 0, 0, 0, 0])
        with self.assertRaises(RuntimeError):
            bounded.compact_k64(counts, copies, table, 1.3)
        copies[2, 1] = -1
        with self.assertRaises(RuntimeError):
            bounded.compact_k64(counts, copies, table, 4)

    def test_peer_device_ids_match_compact_k64(self):
        rng = np.random.default_rng(838)
        home = torch.arange(16, dtype=torch.int32).view(8, 2)
        positions = bounded.device_slot_priority(torch.device("cpu"))
        mega = SimpleNamespace(bind_physical_ids=lambda _, x: x)
        for k in (1, 2, 4, 6, 8, 12, 16):
            choices = [torch.from_numpy(rng.random((r * 3, 16))).topk(k).indices for r in range(8)]
            counts = np.stack([torch.bincount(x.flatten(), minlength=16).numpy() for x in choices])
            copies = np.array([[6, 2], [-1, 6], [0, 6], [-1, -1], [2, 0], [-1, -1], [1, 2], [3, 4]])
            quotas = np.zeros((8, 32), dtype=np.int32)
            quotas.reshape(8, 8, 4)[:, :, :2] = counts.reshape(8, 8, 2)
            for dst, pair in enumerate(copies):
                for j, e in enumerate(pair):
                    if e >= 0:
                        src = 4 * (e // 2) + e % 2
                        moved = quotas[:, src] // 2
                        quotas[:, 4*dst+2+j] = moved
                        quotas[:, src] -= moved
            guests, compact = bounded.compact_k64(counts, copies, quotas, 8)
            for rank, ids in enumerate(choices):
                slots, row = bounded.device_slots(torch.tensor(copies).int(), torch.tensor(quotas), rank)
                self.assertEqual(row.tolist(), compact[rank].tolist())
                self.assertEqual([(r, e) for r, pair in enumerate(slots.tolist()) for e in pair if e >= 0],
                                 list(guests))
                plan = bounded.replica_plan(guests, rank, ids.device)
                expected = _reference_k64(plan, rank, ids, ids.flatten().argsort(stable=True), compact, mega)
                actual = bounded.device_ids(ids, slots, row, home, positions)
                self.assertTrue(torch.equal(actual, expected))


class TestDeviceTopology(unittest.TestCase):
    def test_borrowed_send_indices_preserve_wire_order(self):
        slots = torch.arange(3, dtype=torch.int64)
        for order in ((), (2,), (1, 2), (2, 1), (0, 0)):
            guests = tuple((i + 1, expert) for i, expert in enumerate(order))
            with self.subTest(order=order), patch.object(bounded, "upload", wraps=bounded.upload) as upload:
                plan = bounded.replica_plan(guests, 0, slots.device, 3, 3, local_slots=slots)
                self.assertEqual(plan.send_ids.tolist(), list(order))
                self.assertEqual(upload.call_count, int(order in ((2, 1), (0, 0))))
                self.assertEqual(plan.send_slots, order)

    def test_variable_home_guest_and_ep(self):
        cpu = torch.device("cpu")
        for ranks, h, g in [(2, 1, 1), (3, 4, 1), (4, 4, 3), (16, 3, 2), (32, 4, 4)]:
            with self.subTest(ep=ranks, home=h, guests=g):
                experts = ranks * h
                home = torch.arange(experts, dtype=torch.int32).reshape(ranks, h)
                copies = torch.full((ranks, g), -1, dtype=torch.int32)
                # Move one token from each rank to the preceding destination's last slot.
                copies[:, -1] = home.roll(-1, 0)[:, -1]
                counts = torch.full((ranks, experts), 2, dtype=torch.int32)
                quotas = torch.zeros(ranks, ranks, h+g, dtype=torch.int32)
                quotas[:, :, :h] = 2
                quotas[:, :, h-1] = 1
                quotas[:, :, -1] = 1
                quotas = quotas.flatten(1)
                guests, table = bounded.compact_k64(counts.numpy(), copies.numpy(), quotas.numpy(), 1.)
                ids = home.flatten().flip(0).repeat(2).view(2, -1)
                priority = bounded.device_slot_priority(cpu, ranks, h, g)
                for rank in range(ranks):
                    slots, row = bounded.device_slots(copies, quotas, rank)
                    actual = bounded.device_ids(ids, slots, row, home, priority)
                    plan = bounded.manifest_plan(slots.tolist(), rank, h)
                    self.assertEqual(plan.guest_sources, guests)
                    ref = _reference_k64(plan, rank, ids, ids.flatten().argsort(stable=True), table,
                                           SimpleNamespace(bind_physical_ids=lambda _, x: x))
                    self.assertTrue(torch.equal(actual, ref))
                    self.assertTrue(torch.equal(torch.cat((home, slots), 1).flatten()[actual.long()], ids))

    def test_megamoe_hccl_device_plan_matches_host_ids(self):
        for ranks, h, g in ((2, 1, 1), (3, 3, 2), (8, 2, 2), (16, 4, 3)):
            home = torch.arange(ranks*h, dtype=torch.int32).reshape(ranks, h)
            ids = home.flatten().flip(0).repeat(2).view(2, -1)
            priority = bounded.device_slot_priority(ids.device, ranks, h, g)
            packet = torch.full((ranks, ranks*h+1), 2, dtype=torch.int32)
            packet[:, -1] = ids.numel()
            copies = torch.full((ranks, g), -1, dtype=torch.int32)
            copies[:, -1] = home.roll(-1, 0)[:, -1]
            quotas = torch.zeros(ranks, ranks, h+g, dtype=torch.int32)
            quotas[:, :, :h] = 2
            quotas[:, :, h-1] = quotas[:, :, -1] = 1
            result = SimpleNamespace(copies_by_rank=copies, dispatch_counts=quotas.flatten(1))
            planner = SimpleNamespace(plan=lambda *_: result)
            binding = SimpleNamespace(experts=ranks*h, rank=0, replica_capacity=g, device_route_receive_factor=1.)
            with patch.object(bounded, "_submit_packet", return_value=(packet, None)):
                guests, physical, actual_table, device_table = bounded.current_k64(
                    binding, ids, planner, home, priority,
                )
                expected, table = bounded.compact_k64(packet[:, :-1].numpy(), copies.numpy(),
                                                       result.dispatch_counts.numpy(), 1.)
                self.assertEqual(guests, expected)
                np.testing.assert_array_equal(actual_table, table)
                np.testing.assert_array_equal(device_table.numpy(), table)
                plan = bounded.replica_plan(guests, 0, ids.device, ranks, h)
                ref = _reference_k64(plan, 0, ids, ids.flatten().argsort(stable=True), table,
                                     SimpleNamespace(bind_physical_ids=lambda _, x: x))
                self.assertTrue(torch.equal(physical, ref))
                packet[0, -1] = -1
                with self.assertRaisesRegex(RuntimeError, "Invalid bounded"):
                    bounded.current_k64(binding, ids, planner, home, priority)
                packet[0, -1] = ids.numel()
                copies[0, 0] = -2
                quotas.zero_()
                with self.assertRaisesRegex(RuntimeError, "no K64 placement"):
                    bounded.current_k64(binding, ids, planner, home, priority)

    def test_one_failed_import_rolls_back_group(self):
        from hyper_parallel.distributed.expert_parallel.moonep.peer_weights import PeerWeights
        peers = iter([[(None, (3, 10, 32, 2, 32, True)), (None, (4, 11, 32, 2, 32, True))],
                      [(None, None)]*2, [(None, None), ("unreachable", None)]])

        def vote(output, _value, group):
            output[:] = next(peers)

        with patch.object(torch.distributed, "get_rank", return_value=0), patch.object(
                torch.distributed, "get_world_size", return_value=2), patch.object(
                torch.distributed, "all_gather_object", side_effect=vote), patch.object(
                PeerWeights, "_export"), patch.object(PeerWeights, "_authorize"), patch.object(
                PeerWeights, "_map"), patch.object(PeerWeights, "_release") as release:
            self.assertIsNone(PeerWeights.try_open(None, torch.device("cpu"), 32, 2, (("a", None), ("a", None))))
            release.assert_called_once()


class TestReplicaLinks(unittest.TestCase):
    def test_swap_preserves_source_quotas_and_capacity(self):
        from hyper_parallel.distributed.expert_parallel.moonep.routing.replica_links import ReplicaLinks

        links = ReplicaLinks((0, 0, 1, 1), torch.device("cpu"))
        guests = torch.tensor([[-1], [2], [-1], [0]], dtype=torch.int32)
        quotas = torch.tensor([[3, 0, 1, 3, 2, 0, 2, 1],
                               [1, 0, 1, 1, 2, 0, 0, 3],
                               [2, 0, 1, 0, 1, 0, 2, 0],
                               [2, 0, 1, 0, 3, 0, 0, 0]], dtype=torch.int32)
        all_slots, table = bounded.device_slots(guests, quotas, links=links)
        for rank in range(4):
            slots, row = bounded.device_slots(guests, quotas, rank, links)
            self.assertTrue(torch.equal(all_slots, slots))
            self.assertTrue(torch.equal(table[rank], row))
            self.assertEqual(slots.flatten().tolist(), [-1, 0, -1, 2])
            self.assertTrue(torch.equal(row, quotas[rank, [0, 1, 2, 7, 4, 5, 6, 3]]))

    def test_link_selection_preserves_failed_plan(self):
        from hyper_parallel.distributed.expert_parallel.moonep.routing.replica_links import ReplicaLinks

        links = ReplicaLinks((0, 0, 1, 1), torch.device("cpu"))
        slots = torch.tensor([[-2], [-1], [-1], [-1]], dtype=torch.int32)
        quotas = torch.zeros(4, 8, dtype=torch.int32)
        compact, table = bounded.device_slots(slots, quotas, links=links)
        self.assertEqual(compact[0, 0].item(), -2)
        self.assertTrue(torch.equal(table, quotas))

    def test_remote_guest_retained_if_local_would_raise_peak(self):
        from hyper_parallel.distributed.expert_parallel.moonep.routing.replica_links import ReplicaLinks

        links = ReplicaLinks((0, 0, 1, 1), torch.device("cpu"))
        guests = torch.tensor([[-1], [-1], [0], [-1]], dtype=torch.int32)
        quotas = torch.tensor([[8, 0, 8, 0, 4, 4, 8, 0]] * 4, dtype=torch.int32)
        self.assertEqual(links.select(guests, quotas).tolist(), list(range(4)))

    def test_repaired_or_repeated_experts_keep_original_order(self):
        from hyper_parallel.distributed.expert_parallel.moonep.routing.replica_links import ReplicaLinks

        links = ReplicaLinks((0, 0, 1, 1), torch.device("cpu"))
        for guests in ([[2, 3], [-1, -1], [0, -1], [-1, -1]],
                       [[4, -1], [4, -1], [-1, -1], [-1, -1]]):
            slots = torch.tensor(guests, dtype=torch.int32)
            quotas = torch.ones(4, 4, 4, dtype=torch.int32)
            quotas[:, :, 2:] = (slots >= 0).int()
            self.assertEqual(links.select(slots, quotas.flatten(1)).tolist(), list(range(4)))


class TestMoonDeviceBF16(unittest.TestCase):
    """The same device placement drives explicit BF16 Push counts and HCCL."""

    def binding(self, **overrides):
        options = dict(ep_group=None, ep_size=2, num_experts=4, top_k=1, replica_capacity=2,
                       precision="bf16", device_route_token_bound=128, placement_policy="bounded",
                       replica_planner="moonep", weight_transport="hccl", device_route_receive_factor=1.3)
        with patch.object(torch.distributed, "get_rank", return_value=0):
            return CollectiveExpertBinding(None, lambda: (), **{**options, **overrides})

    def test_bf16_device_gradient_stream_override(self):
        self.assertIsNone(self.binding().defer_replica_gradients)
        for value in (True, False):
            self.assertIs(self.binding(defer_replica_gradients=value).defer_replica_gradients, value)
        with self.assertRaisesRegex(ValueError, "defer_replica_gradients"):
            self.binding(defer_replica_gradients=1)

    def test_transport_aliases_and_precision_guards(self):
        for name, expected in (("k64", "hccl"), ("k64_peer", "peer")):
            b = self.binding(replica_planner=name, weight_transport=None, precision="mxfp8",
                             cache_backward_weights=True)
            self.assertEqual((b.replica_planner, b.weight_transport), ("moonep", expected))
        for options in (dict(weight_transport="peer"), dict(cache_backward_weights=True),
                        dict(replica_planner="host"), dict(placement_policy="balanced"),
                        dict(replica_planner="k64_peer", weight_transport="hccl"),
                        dict(device_route_token_bound=None), dict(device_route_receive_factor=0.9)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.binding(**options)

    def test_bf16_summary_distinguishes_source_tokens_from_destination_load(self):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import MegaMoeExecution

        table = torch.tensor([[1, 1, 0, 1, 0, 1], [1, 0, 0, 0, 1, 0]], dtype=torch.int32)
        ids = torch.tensor([[0, 3], [1, 5]], dtype=torch.int32)
        replica = bounded.replica_plan(((1, 0),), 0, ids.device, 2, 2)
        plan = MegaMoeExecution.bind_physical_ids(replica, ids, table.numpy(), 0, table)
        self.assertIs(plan.prepared.counts_by_source, table)
        self.assertEqual(plan.prepared.host_summary_rows, [[0, 2, 0, 4, 0, 1, 3, 0], [0, 1, 0, 2, 0, 1, 3, 1]])
        self.assertEqual(plan.token_send, [2, 2])
        self.assertEqual(plan.token_recv, [2, 1])
        with self.assertRaisesRegex(ValueError, "physical counts"):
            MegaMoeExecution.bind_physical_ids(replica, ids, table.numpy(), 0, table[:, :2])

    def test_bf16_explicit_counts_follow_compacted_guest_and_replay(self):
        from hyper_parallel.distributed.expert_parallel.moonep.megamoe_execution import MegaMoeExecution
        from hyper_parallel.distributed.expert_parallel.moonep.runtime import MoonEPExecutionService

        b = self.binding()
        b.owner = SimpleNamespace()
        service = MoonEPExecutionService([b], use_megamoe=True)
        service.megamoe = SimpleNamespace(validate_inputs=lambda *args: None,
                                          bind_physical_ids=MegaMoeExecution.bind_physical_ids)
        service.home_ids = torch.arange(4, dtype=torch.int32).view(2, 2)
        service.priority = bounded.device_slot_priority(torch.device("cpu"), 2, 2, 2)
        ids = torch.zeros((128, 1), dtype=torch.int32)
        packet = torch.tensor([[0, 128, 0, 128, 0, 0, 0]] * 2, dtype=torch.int32)
        # Rank 1 borrows expert 0 in slot 3. Compaction moves it to physical ID 6.
        quotas = torch.zeros((2, 8), dtype=torch.int32)
        quotas[0, 0] = quotas[1, 7] = 128
        from hyper_multicore.modules.mega_moe.hot_replica import mx_fixed_route

        b.owner.config = SimpleNamespace(hidden_size=5120)
        wire = torch.nn.functional.pad(quotas, (3, 0))
        copies = torch.tensor([[-1, -1], [-1, 0]], dtype=torch.int32)
        with patch.object(mx_fixed_route, "device_ub_bytes", return_value=192 * 1024):
            service.device_planner = MegaMoeExecution.bind_replica_planner(b, ids.device, (0, 0))
        with patch.object(bounded, "_submit_packet", return_value=(packet, None)) as vote, patch.object(
                mx_fixed_route.multicore_ops, "moonep_device_plan", return_value=(wire, copies)) as native:
            for rank in range(2):
                b.rank = rank
                for _ in range(2):
                    service._collective_forward_execution(b, rank, None, ids, ids.float())
                plan = service.executions[rank][1]
                self.assertEqual(plan.token_send, [128, 0] if rank == 0 else [0, 128])
                self.assertEqual(plan.token_recv, plan.token_send)
                self.assertEqual(plan.weight_recv, [0, 0] if rank == 0 else [1, 0])
                self.assertEqual(plan.weight_send, [0, 1] if rank == 0 else [0, 0])
                table = plan.prepared.counts_by_source
                self.assertEqual(table.dtype, torch.int32)
                self.assertEqual(table.device, ids.device)
                self.assertEqual(plan.prepared.host_summary_rows, [[0, 128, 0, 128, 0, 128, 128, 0]] * 2)
                self.assertEqual(table[1, 6].item(), 128)
                self.assertEqual(table[1, 7].item(), 0)
                histogram = torch.bincount(plan.prepared.virtual_ids.flatten().long(), minlength=8)
                self.assertTrue(torch.equal(histogram, table[rank]))
            self.assertEqual(vote.call_count, 2)
            self.assertEqual(native.call_count, 2)
            self.assertEqual(native.call_args.args[-4:], (1, 5120, 130, 2))
        service.device_planner = None
        with self.assertRaisesRegex(RuntimeError, "MoonEPDevicePlanner"):
            service._bind_bounded(b, None, ids, ids.float())
        service.notify_fsdp_prefetch(b, b.owner, None, "forward")
        self.assertFalse(service.forward_prefetch)
