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
"""Unit tests for the single-process fake distributed backend.

Torch-free cases cover the logical-world environment contract; torch-dependent
classes are skipped when torch is not installed. NPU-only cases self-skip on
machines without an NPU runtime.
"""

import os
import shutil
import unittest

from hyper_parallel.distributed.fake_backend import (
    ensure_fake_backend_supports_device,
    verify_fake_backend_bound,
)

try:
    import torch  # noqa: F401 pylint: disable=unused-import
    import torch.distributed as dist

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

_SAVED_ENV_KEYS = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestFakeProcessGroup(unittest.TestCase):
    """Fake PG behaviour with rank and world size passed explicitly."""

    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}
        os.environ["WORLD_SIZE"] = "8"

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_init_reports_logical_world_size(self):
        # rank/world_size must be explicit: the fake backend skips env
        # rendezvous and would otherwise default to -1/-1.
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        self.assertTrue(dist.is_initialized())
        self.assertEqual(dist.get_world_size(), 8)
        self.assertEqual(dist.get_rank(), 0)

    def test_init_accepts_non_zero_logical_rank(self):
        # PyTorch's _create_fake_pg forwards group_rank/group_size verbatim,
        # so a single process can stand for any rank of the logical world.
        dist.init_process_group(backend="fake", rank=5, world_size=8)
        self.assertEqual(dist.get_rank(), 5)
        self.assertEqual(dist.get_world_size(), 8)
        self.assertEqual(dist.get_backend(), "fake")

    def test_collectives_complete_without_communicator(self):
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        tensor = torch.ones(4)
        dist.all_reduce(tensor)
        self.assertTrue(torch.equal(tensor, torch.ones(4)))
        dist.barrier()

    def test_subgroup_creation_inherits_fake_backend(self):
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        group = dist.new_group(ranks=[0, 1])
        self.assertIsNotNone(group)
        self.assertEqual(dist.get_backend(group), "fake")


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestDeviceBinding(unittest.TestCase):
    """Accelerator binding for the fake backend.

    ``meta`` stands in for ``npu``: binding a backend to a device type needs
    no hardware, so the NPU failure mode ("No backend type associated with
    device type npu") is reproduced exactly on a CPU-only machine.
    """

    STANDIN = "meta"

    def setUp(self):
        from hyper_parallel.distributed import fake_backend

        self._fake_backend = fake_backend
        capability = fake_backend._fake_capability(dist)
        if capability is None:
            self.skipTest("this torch build has no fake distributed backend")
        self._capability = capability
        self._snapshot = list(capability)
        self._default_map = dict(dist.Backend.default_device_backend_map)
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}
        os.environ["WORLD_SIZE"] = "8"

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        # Restore in place: the PG factory reads this very list object.
        self._capability[:] = self._snapshot
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_appends_device_to_fake_capability_only(self):
        self.assertNotIn(self.STANDIN, self._capability)
        self.assertTrue(ensure_fake_backend_supports_device(self.STANDIN))
        self.assertIn(self.STANDIN, self._capability)
        # The device -> default backend NAME map must stay untouched: it is
        # what a real HCCL init consults (pytorch/pytorch#159945).
        self.assertEqual(dist.Backend.default_device_backend_map, self._default_map)
        # Idempotent: a second call neither duplicates nor rewrites anything.
        self.assertTrue(ensure_fake_backend_supports_device(self.STANDIN))
        self.assertEqual(self._capability.count(self.STANDIN), 1)

    def test_binding_is_reapplied_if_capability_was_reset(self):
        self.assertTrue(ensure_fake_backend_supports_device(self.STANDIN))
        self._capability.remove(self.STANDIN)
        self.assertTrue(ensure_fake_backend_supports_device(self.STANDIN))
        self.assertIn(self.STANDIN, self._capability)
        self.assertEqual(self._capability.count(self.STANDIN), 1)

    def test_default_group_and_subgroup_bind_the_device(self):
        """Default and subgroup process groups resolve the appended device backend."""
        ensure_fake_backend_supports_device(self.STANDIN)
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        self.assertTrue(verify_fake_backend_bound(self.STANDIN))
        default_group = dist.distributed_c10d._get_default_group()
        backend = default_group._get_backend(torch.device(self.STANDIN))
        self.assertIn("Fake", type(backend).__name__)

        # new_group() without an explicit backend re-reads the same capability
        # list, so subgroups (mesh axes) bind the device as well.
        group = dist.new_group(ranks=[0, 1])
        self.assertEqual(dist.get_backend(group), "fake")
        subgroup_backend = group._get_backend(torch.device(self.STANDIN))
        self.assertIn("Fake", type(subgroup_backend).__name__)

    def test_unbound_device_fails_at_init_verification(self):
        # Without the binding, the PG is created fine but has no backend for
        # the device: exactly the state the internal NPU run crashed in.
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        with self.assertRaises(RuntimeError) as ctx:
            verify_fake_backend_bound(self.STANDIN)
        self.assertIn("ensure_fake_backend_supports_device", str(ctx.exception))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestFakeParallelLayout(unittest.TestCase):
    """Logical world size flows through the pure topology resolver."""

    def test_dp_size_derived_from_logical_world(self):
        """Data-parallel size follows the declared logical world, not local hardware."""
        from hyper_parallel.distributed.mesh import (
            ParallelTopologySpec,
            resolve_parallel_layout,
        )

        spec = ParallelTopologySpec(
            tp_size=2, cp_size=1, pp_size=1, ep_size=1,
            dp_shard_size=1, edp_shard_size=1,
            sequence_parallel=False, loss_parallel=False,
        )
        layout = resolve_parallel_layout(spec, world_size=8)
        self.assertEqual(layout.dp_size, 4)

    def test_rejects_indivisible_world(self):
        """A world not divisible by the parallel product is rejected."""
        from hyper_parallel.distributed.mesh import (
            ParallelTopologySpec,
            resolve_parallel_layout,
        )

        spec = ParallelTopologySpec(
            tp_size=3, cp_size=1, pp_size=1, ep_size=1,
            dp_shard_size=1, edp_shard_size=1,
            sequence_parallel=False, loss_parallel=False,
        )
        with self.assertRaises(ValueError):
            resolve_parallel_layout(spec, world_size=8)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestDryRunExpertTransport(unittest.TestCase):
    """Expert-parallel exchange with the dry-run runtime patches installed.

    torch's FakeProcessGroup leaves all-to-all outputs untouched, so a ragged
    MoE dispatch cannot learn its receive counts (the internal NPU run failed
    with "all EP ranks must agree ..."). The dry-run patches return the sent
    rows straight back and fold global expert IDs onto local ones. Everything
    below runs on CPU.
    """

    NUM_EXPERTS = 8
    EP_SIZE = 2

    class _Mesh:
        """Minimal mesh exposing the group accessors EPContext reads."""

        ndim = 1

        def __init__(self, group):
            self._group = group

        def size(self):
            return TestDryRunExpertTransport.EP_SIZE

        def get_local_rank(self):
            return dist.get_rank(self._group)

        def get_group(self):
            return self._group

    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}
        os.environ["WORLD_SIZE"] = "8"
        dist.init_process_group(backend="fake", rank=0, world_size=8)
        self._group = dist.new_group(ranks=[0, 1])

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _slots(self):
        generator = torch.Generator().manual_seed(0)
        # Expert IDs ascending, as the slot protocol requires; experts 4-7 are
        # owned by the (absent) peer rank.
        ids = torch.tensor([0, 2, 3, 5, 6, 7], dtype=torch.int64)
        hidden = torch.randn(ids.numel(), 4, generator=generator, requires_grad=True)
        weights = torch.rand(ids.numel(), generator=generator, requires_grad=True)
        return hidden, ids, weights

    def test_counts_come_back_unchanged_with_flags(self):
        from hyper_parallel.distributed.expert_parallel import collectives
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        metadata = torch.tensor([[3, 1], [3, 1]], dtype=torch.int64)
        with dry_run_patches():
            received = collectives.ep_exchange_counts(metadata, self._group)
        self.assertTrue(torch.equal(received, metadata))
        self.assertIsNot(received, metadata)

    def test_exchange_is_identity_and_passes_gradients(self):
        """Exchange returns every row back and preserves autograd gradients."""
        from hyper_parallel.distributed.expert_parallel import collectives
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        with dry_run_patches():
            for name in ("ep_all_to_all", "ep_all_to_all_async"):
                with self.subTest(exchange=name):
                    rows = torch.randn(6, 4, requires_grad=True)
                    out = getattr(collectives, name)(rows, [4, 2], [4, 2], self._group)
                    self.assertEqual(out.shape, (6, 4))
                    self.assertTrue(torch.equal(out.detach(), rows.detach()))
                    out.sum().backward()
                    self.assertTrue(torch.equal(rows.grad, torch.ones_like(rows)))

    def test_exchange_rejects_mismatched_receive_total(self):
        from hyper_parallel.distributed.expert_parallel import collectives
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        # A caller whose receive counts came from elsewhere (not the mirrored
        # count exchange) must fail loudly rather than hand back wrong shapes.
        with dry_run_patches():
            with self.assertRaises(ValueError):
                collectives.ep_all_to_all(torch.randn(6, 4), [4, 2], [6, 2], self._group)

    def test_dispatch_and_combine_keep_every_slot(self):
        """Dispatch and combine keep every local slot and round-trip the hidden states."""
        from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        with dry_run_patches():
            context = EPContext(
                self._Mesh(self._group), num_experts=self.NUM_EXPERTS, overlap_shared_expert=False)
            hidden, ids, weights = self._slots()
            received, counts, _, send, receive, recv_inverse = context.dispatch(hidden, ids, weights)
            local_experts = self.NUM_EXPERTS // self.EP_SIZE

            # Row counts are those of a balanced EP run: every slot is computed.
            self.assertEqual(send, receive)
            self.assertEqual(tuple(counts.shape), (local_experts,))
            self.assertEqual(int(counts.sum()), ids.numel())
            self.assertEqual(received.shape, hidden.shape)
            self.assertEqual(int(recv_inverse.min()), 0)
            self.assertEqual(int(recv_inverse.max()), ids.numel() - 1)

            # Identity experts: combine returns each slot's own row, in slot order.
            returned = context.combine(received, send, receive, recv_inverse)
            self.assertTrue(torch.equal(returned.detach(), hidden.detach()))
            returned.sum().backward()
            self.assertTrue(torch.equal(hidden.grad, torch.ones_like(hidden)))

    def test_legacy_dispatch_folds_onto_local_experts(self):
        """Legacy dispatch folds global expert IDs onto this rank's local range."""
        from hyper_parallel.distributed.expert_parallel import experts as ep_experts
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        seen = {}

        class _Experts:
            local_expert_count = self.NUM_EXPERTS // self.EP_SIZE

            def __call__(self, states, indices):
                seen["indices"] = indices
                seen["rows"] = states.shape[0]
                return states

        class _Module:
            experts = _Experts()

        rows = torch.randn(6, 4)
        indices = torch.tensor([[0], [2], [3], [5], [6], [7]], dtype=torch.int64)
        with dry_run_patches():
            out = ep_experts._run_ep_local_experts(  # pylint: disable=protected-access
                _Module(), rows, indices, [3, 3], [3, 3], self._group, expert_offset=4)
        self.assertEqual(out.shape, rows.shape)
        self.assertEqual(seen["rows"], rows.shape[0])
        self.assertTrue(torch.equal(
            seen["indices"], torch.tensor([0, 2, 3, 1, 2, 3], dtype=torch.int64)))

    def test_runtime_patches_are_restored_after_the_block(self):
        """Leaving the dry-run block restores every patched module attribute."""
        from hyper_parallel.data.tools import io
        from hyper_parallel.distributed.expert_parallel import collectives, experts
        from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches

        originals = {
            "counts": collectives.ep_exchange_counts,
            "all_to_all": collectives.ep_all_to_all,
            "local_indices": experts._local_expert_indices,  # pylint: disable=protected-access
            "cache_owner": io._is_index_cache_owner,  # pylint: disable=protected-access
        }
        with dry_run_patches():
            self.assertIsNot(collectives.ep_exchange_counts, originals["counts"])
            self.assertIsNot(collectives.ep_all_to_all, originals["all_to_all"])
            self.assertIsNot(experts._local_expert_indices, originals["local_indices"])
            self.assertIsNot(io._is_index_cache_owner, originals["cache_owner"])
            self.assertTrue(io._is_index_cache_owner(3))  # pylint: disable=protected-access
        self.assertIs(collectives.ep_exchange_counts, originals["counts"])
        self.assertIs(collectives.ep_all_to_all, originals["all_to_all"])
        self.assertIs(experts._local_expert_indices, originals["local_indices"])
        self.assertIs(io._is_index_cache_owner, originals["cache_owner"])


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestFakeCheckpoint(unittest.TestCase):
    """DCP save and single-process restore under the fake backend."""

    def setUp(self):
        import tempfile
        self._tmp = tempfile.mkdtemp(prefix="hp_fake_ckpt_")
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}
        os.environ["WORLD_SIZE"] = "1"
        dist.init_process_group(backend="fake", rank=0, world_size=1)

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        shutil.rmtree(self._tmp, ignore_errors=True)
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_dcp_save_and_load_roundtrip(self):
        from hyper_parallel.core import distributed_checkpoint as dcp

        original = {"weights": torch.arange(8, dtype=torch.float32)}
        dcp.save(original, checkpoint_id=self._tmp)

        restored = {"weights": torch.zeros(8, dtype=torch.float32)}
        dcp.load(restored, checkpoint_id=self._tmp)
        self.assertTrue(torch.equal(restored["weights"], original["weights"]))


if __name__ == "__main__":
    unittest.main()
