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
"""CPU-only precision checks for owner-local Host Engram rows."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint
from safetensors.torch import save_file

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.graph_shard_init import maybe_shard_meta_parameters
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.sinkhorn import Sinkhorn
from hyper_parallel.components.modules.engram import Engram, NgramHashMapping
from hyper_parallel.components.checkpoint.weight_conversion import WeightRenaming
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import DeepseekV41HostState
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_optimizer import HostSparseOptimizerCoordinator
from hyper_parallel.models._transformers.model_builder import (
    _validate_external_state_build,
    _validate_optimize_dtype,
    apply_model_init_dtype,
    validate_model_init_dtype,
)
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.models.external_state import ExternalLoadContext
from tests.common.engram_family import mock_vp_group


class TestHostEngramTable(unittest.TestCase):
    """Compare touched-row gradients with a full device-style embedding."""

    def test_bf16_model_keeps_fp32_host_rows_and_sparse_grads(self):
        """Convert dense weights while preserving FP32 host rows and gradients.

        Feature: BF16 Host Engram build and lookup.
        Description: Bind a Host table with BF16 compute and convert the model.
        Expectation: Dense state and lookup are BF16; CPU rows and sparse gradients stay FP32.
        """
        model = torch.nn.Module()
        model.dense = torch.nn.Linear(2, 2)
        model.embed = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        model.embed.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        state = DeepseekV41HostState(model, {"embed": model.embed}, None)
        model._hp_external_state = state  # pylint: disable=protected-access
        torch.utils.swap_tensors(model.embed.weight, torch.nn.Parameter(torch.arange(32).float().view(16, 2)))

        apply_model_init_dtype(model, "bfloat16")
        validate_model_init_dtype(model, "bfloat16")
        _validate_optimize_dtype(model, fp32_main_params=False)
        state.check_identities()
        self.assertEqual(model.dense.weight.dtype, torch.bfloat16)
        self.assertEqual(model.embed.weight.dtype, torch.float32)
        values = model.embed(torch.tensor([2, 10, 2]))
        self.assertEqual(values.dtype, torch.bfloat16)
        self.assertEqual(model.embed.host_to_device_bytes, 2 * 2 * 2)
        values.backward(torch.ones_like(values))
        pending = model.embed.coalesce_pending()
        self.assertEqual(pending.dtype, torch.float32)
        torch.testing.assert_close(pending.to_dense()[2], torch.tensor([2.0, 2.0]))

    def test_host_precision_modes_require_matching_reduction(self):
        """Accept the two supported dense precision policies.

        Feature: Host Engram build policy validation.
        Description: Check FP32 main and native BF16 optimizer configurations.
        Expectation: Matching reduction dtypes pass; a mixed policy is rejected.
        """
        precision = SimpleNamespace(
            param_dtype="bfloat16", reduce_dtype="bfloat16",
            cast_forward_inputs=False, output_dtype=None,
        )
        manager = SimpleNamespace(config=SimpleNamespace(mix_precision=precision))
        setup = SimpleNamespace(fp32_main_params=False)
        _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "bfloat16 reduction policy"):
            precision.reduce_dtype = "float32"
            _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)

        setup.fp32_main_params = True
        _validate_external_state_build(object(), False, setup, manager, torch.float32)
        with self.assertRaisesRegex(ValueError, "float32 with fp32 main parameters"):
            _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)

    def test_joint_graph_uses_strategy_and_rejects_incompatible_precision(self) -> None:
        """Only graph builds may validate against the strategy without an eager manager."""
        precision = SimpleNamespace(param_dtype="bfloat16", reduce_dtype="bfloat16",
                                    cast_forward_inputs=False, output_dtype=None)
        setup = SimpleNamespace(fp32_main_params=False, strategy_config=SimpleNamespace(mix_precision=precision))
        _validate_external_state_build(object(), False, setup, None, torch.bfloat16, graph_mode=True)
        with self.assertRaisesRegex(ValueError, "reduction policy"):
            _validate_external_state_build(object(), False, setup, None, torch.bfloat16)
        for field, value in (("reduce_dtype", "float32"), ("param_dtype", "float32"),
                             ("cast_forward_inputs", True), ("output_dtype", "float32")):
            with self.subTest(field=field), patch.object(precision, field, value), self.assertRaises(ValueError):
                _validate_external_state_build(object(), False, setup, None, torch.bfloat16, graph_mode=True)

    def test_host_fsdp_schedule_is_checked_before_sharding_or_casts(self) -> None:
        """Reject eager-only dense schedules even when all dense tensors are BF16."""
        precision = FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16", reduce_dtype="bfloat16", cast_forward_inputs=False,
        )
        model = torch.nn.Linear(4, 4, bias=False, device="meta", dtype=torch.bfloat16)
        model.embed = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty(16, 2, device="meta")), logical_rows=13,
        )
        model.embed.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        external = DeepseekV41HostState(model, {"embed": model.embed}, None)
        model._hp_external_state = external  # pylint: disable=protected-access
        for field, value in (("requires_grad_sync", False), ("replicate_params", ["weight"]),
                             ("enable_offload", True)):
            config = FSDP2Config(dp_shard_size=2, mix_precision=precision, **{field: value})
            setup = SimpleNamespace(fp32_main_params=False, strategy_config=config)
            with self.subTest(field=field):
                _validate_external_state_build(external, False, setup, SimpleNamespace(config=config),
                                               torch.bfloat16)
                with self.assertRaisesRegex(ValueError, field):
                    _validate_external_state_build(external, False, setup, None, torch.bfloat16, graph_mode=True)
                with self.assertRaisesRegex(ValueError, field):
                    maybe_shard_meta_parameters(model, None, setup, None, is_meta_device=True,
                                                load_base_model=False, validate_placement=False, external=external)
        torch.utils.swap_tensors(model.embed.weight, torch.nn.Parameter(torch.zeros(16, 2)))
        for dtype in (torch.bfloat16, torch.float32):
            model.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=dtype))
            for field, value in (("requires_grad_sync", False), ("replicate_params", ["weight"]),
                                 ("enable_offload", True)):
                for policy in (precision, FSDP2MixedPrecisionConfig()):
                    config = FSDP2Config(mix_precision=policy, **{field: value})
                    compiler = GraphCompiler(
                        model, lambda mod, x: mod(x).sum(), PassConfig(fsdp_enabled=True),
                        trainer_config=SimpleNamespace(fsdp_config=config), device=torch.device("cpu"),
                    )
                    with (
                        self.subTest(dtype=dtype, field=field, policy=policy),
                        self.assertRaisesRegex(ValueError, field),
                    ):
                        compiler.compile(x=torch.ones(1, 4, dtype=torch.bfloat16))
                    self.assertFalse(compiler.parameter_shapes)
                    self.assertIsNone(compiler.joint_graph)
                    self.assertEqual(model.weight.shape, (4, 4))
                    self.assertEqual(model.embed.lookup_calls, 0)
                    self.assertIsNone(model.weight.grad)

    def test_joint_graph_uses_current_requests_without_dense_table_state(self) -> None:
        """Trace without writes, then accumulate one sparse contribution per invocation."""
        model = torch.nn.Module()
        model.scale = torch.nn.Parameter(torch.ones(2))
        model.embed = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty(17, 2, device="meta")), logical_rows=16,
        )
        table = model.embed
        table.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        torch.utils.swap_tensors(table.weight, torch.nn.Parameter(torch.arange(34).float().view(17, 2)))
        model._hp_external_state = DeepseekV41HostState(model, {"embed": table}, None)

        def train(module, ids):
            rows = module.embed(ids).float()
            return (rows * module.scale).sum()

        compiler = GraphCompiler(model, train, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        compiler.compile(ids=torch.tensor([0, 1, 0]))
        self.assertNotIn("embed.weight", compiler.joint_graph.state_fqns)
        self.assertEqual((table.lookup_calls, table.backward_calls), (0, 0))
        for step, ids in enumerate((torch.tensor([3, 3, 3]), torch.tensor([3, 4, 15])), 1):
            with torch.no_grad():
                table.weight[3].add_(1)
            expected = table.weight.detach()[ids].sum()
            loss, _ = compiler.forward_backward(ids=ids)
            torch.testing.assert_close(loss, expected, atol=0, rtol=0)
            self.assertIsNone(table.weight.grad)
            self.assertEqual((table.lookup_calls, table.backward_calls), (step, step))
        pending = table.coalesce_pending()
        self.assertEqual(pending.indices().tolist(), [[3, 4, 15]])
        self.assertEqual(pending.values().tolist(), [[4., 4.], [1., 1.], [1., 1.]])
        table.clear_step()
        self.assertFalse(table.pending_chunks)
        self.assertEqual((table.lookup_calls, table.backward_calls), (0, 0))

    @staticmethod
    def _joint_model():
        """Build a small model with a bound Host table for joint graph tests."""
        model = torch.nn.Module()
        model.scale = torch.nn.Parameter(torch.ones(2))
        model.embed = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty(8, 2, device="meta")), logical_rows=7,
        )
        model.embed.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        torch.utils.swap_tensors(model.embed.weight, torch.nn.Parameter(torch.ones(8, 2)))
        model._hp_external_state = DeepseekV41HostState(model, {"embed": model.embed}, None)
        return model

    def test_joint_lookups_share_an_id_buffer(self):
        """Writes to the next slice must not invalidate an earlier lookup's backward."""
        def train(mod, first, second):
            scratch = first.new_empty((2, first.numel()))
            left, right = scratch[0], scratch[1]
            left.copy_(first)
            a = mod.embed(left)
            right.copy_(second)
            b = mod.embed(right)
            loss = (a.float() * mod.scale).sum() + 3 * (b.float() * mod.scale).sum()
            return loss, {"a": a, "b": b}

        for dtype in (torch.int32, torch.int64):
            model = self._joint_model()
            with torch.no_grad():
                model.embed.weight.copy_(torch.arange(16).view(8, 2))
            compiler = GraphCompiler(model, train, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
            for first, second, expected in [
                    ([3, 3, 4], [4, 4, 5], {3: 2, 4: 7, 5: 3}),
                    ([1, 2, 1], [6, 1, 6], {1: 5, 2: 1, 6: 6})]:
                with self.subTest(dtype=dtype, first=first):
                    loss, rows = compiler.forward_backward(first=torch.tensor(first, dtype=dtype),
                                                           second=torch.tensor(second, dtype=dtype))
                    a, b = (model.embed.weight.detach()[ids] for ids in (first, second))
                    self.assertTrue(torch.equal(rows["a"], a.bfloat16()))
                    self.assertTrue(torch.equal(rows["b"], b.bfloat16()))
                    self.assertTrue(torch.equal(model.scale.grad, a.sum(0) + 3 * b.sum(0)))
                    self.assertEqual(loss.item(), (a.sum() + 3 * b.sum()).item())
                    grad = model.embed.coalesce_pending()
                    self.assertEqual(grad.indices().tolist(), [list(expected)])
                    self.assertEqual(grad.values().tolist(), [[n, n] for n in expected.values()])
                    self.assertEqual((model.embed.lookup_calls, model.embed.backward_calls), (2, 2))
                    self.assertIsNone(model.embed.weight.grad)
                    model.embed.clear_step()
                    model.zero_grad()

    def test_joint_graph_rejects_main_params_and_muon(self):
        """Reject FP32 main parameters and optimizers requiring matrix layouts."""
        model = self._joint_model()
        state = model._hp_external_state
        passes = PassConfig(fsdp_enabled=True)
        with self.assertRaisesRegex(ValueError, "main params"):
            state.validate_joint_graph(passes, fp32_main_params=True)

        matrix = torch.nn.Parameter(torch.ones(2, 4))
        state.optimizer = SimpleNamespace(chained_optimizers=[torch.optim.AdamW([model.scale]), Muon([matrix])])
        with self.assertRaisesRegex(ValueError, "Muon"):
            state.validate_joint_graph(passes, fp32_main_params=False)

    def test_joint_layout_refresh_checks_dense_parameter_identity(self):
        """Allow refreshing layouts until a parameter owned by the dense optimizer is replaced."""
        model = self._joint_model()
        state = model._hp_external_state
        state.bind_joint_layouts(None)
        original = model.scale
        dense = ChainedOptimizer(model, {"dense": torch.optim.AdamW([original], foreach=False)})
        target = Mock()
        target.build.return_value.get_optimizer.return_value = dense
        optimizer = state.build_optimizer(SimpleNamespace(target=target), wrap_dense=lambda value: value)
        target.build.assert_called_once_with(model=model, excluded_param_ids={id(model.embed.weight)})
        state.bind_joint_layouts(None)
        self.assertIs(optimizer.dense, dense)

        model.scale = torch.nn.Parameter(torch.ones_like(original))
        with self.assertRaisesRegex(RuntimeError, "Dense parameters changed"):
            state.bind_joint_layouts(None)
        self.assertIs(dense.param_groups[0]["params"][0], original)

    def test_joint_sinkhorn_without_muon(self):
        """Reject local balancing even when the dense optimizer contains no Muon leaf."""
        model = self._joint_model()
        matrix = torch.nn.Parameter(torch.ones(2, 4))
        state = model._hp_external_state
        state.optimizer = SimpleNamespace(chained_optimizers=[
            torch.optim.AdamW([model.scale]), Sinkhorn([matrix]), torch.optim.SparseAdam([model.embed.weight]),
        ])
        with self.assertRaisesRegex(ValueError, "Sinkhorn"):
            state.validate_joint_graph(PassConfig(fsdp_enabled=True), False)

    def test_public_graph_checks_lookup_binding(self):
        """Direct capture and replay require the same lookup contract as compilation."""
        model = self._joint_model()
        inputs = {"ids": torch.tensor([1, 1, 3])}

        def train(mod, ids):
            return (mod.embed(ids) * mod.scale).sum()

        graph = trace_model_graph(model, train, inputs)
        for attr, invalid, reason in (("lookup_compute_dtype", torch.float32, "BF16"), ("partition", None, "VP=1")):
            with self.subTest(attr=attr), patch.object(model.embed, attr, invalid):
                with self.assertRaisesRegex(ValueError, reason):
                    trace_model_graph(model, train, inputs)
                with self.assertRaisesRegex(ValueError, reason):
                    run_traced_graph(graph, model, inputs)
                self.assertEqual(model.embed.lookup_calls, 0)
                self.assertFalse(model.embed.pending_chunks)
        run_traced_graph(graph, model, inputs)
        self.assertEqual(model.embed.backward_calls, 1)

    def test_joint_input_cannot_mutate_external_storage(self):
        """Detect aliases outside the dense state, including offset views on replay."""
        model = self._joint_model()
        weight = model.embed.weight
        original = weight.detach().clone()

        def train(mod, ids, extra):
            extra.add_(1)
            return (mod.embed(ids) * mod.scale).sum() + extra.sum()

        for value in (weight, weight.detach()[2:5], weight.detach().view(-1)):
            inputs = {"ids": torch.tensor([0, 1]), "extra": value}
            with self.assertRaisesRegex(ValueError, "aliases.*embed.weight"):
                trace_model_graph(model, train, inputs)
            independent = dict(inputs, extra=value.detach().clone())
            graph = trace_model_graph(model, train, independent)
            self.assertNotIn("embed.weight", graph.state_fqns)
            with self.assertRaisesRegex(ValueError, "aliases.*embed.weight"):
                run_traced_graph(graph, model, inputs, validate_inputs=False)
            self.assertTrue(torch.equal(weight, original))
            self.assertEqual(model.embed.lookup_calls, 0)
            self.assertFalse(model.embed.pending_chunks)

    def test_trainability_change_requires_new_trace(self):
        """Guard both transitions before the first lookup or gradient write."""
        for frozen in (True, False):
            model = self._joint_model()
            model.embed.weight.requires_grad_(frozen)
            compiler = GraphCompiler(model, lambda mod, ids: (mod.embed(ids) * mod.scale).sum(),
                                     PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
            ids = torch.tensor([2, 3])
            compiler.compile(ids=ids)
            model.embed.weight.requires_grad_(not frozen)
            with self.assertRaisesRegex(ValueError, "requires_grad"):
                compiler.forward_backward(ids=ids)
            self.assertFalse(model.embed.pending_chunks)
            self.assertEqual(model.embed.lookup_calls, 0)
            self.assertIsNone(model.scale.grad)

    def test_unconsumed_lookup_validates_and_counts(self):
        """FX must retain owner validation even if its values are unused."""
        model = self._joint_model()

        def train(mod, ids):
            mod.embed(ids)
            return mod.scale.square().sum()

        compiler = GraphCompiler(model, train, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        compiler.forward_backward(ids=torch.tensor([3, 3]))
        self.assertEqual((model.embed.lookup_calls, model.embed.backward_calls), (1, 0))
        self.assertEqual(model.embed.transfer_stats()["D2H"]["calls"], 0)
        with self.assertRaises(IndexError):
            compiler.forward_backward(ids=torch.tensor([3, 7]))
        self.assertFalse(model.embed.pending_chunks)

    def test_layout_failure_blocks_replay_and_hooks(self):
        """A failed layout binding must poison even a graph whose passes succeeded."""
        model = self._joint_model()
        compiler = GraphCompiler(model, lambda mod, ids: (mod.embed(ids) * mod.scale).sum(),
                                 PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        ids = torch.tensor([2, 3])
        state = model._hp_external_state
        with patch.object(state, "bind_joint_layouts", side_effect=ValueError("binding failed")):
            with self.assertRaisesRegex(ValueError, "binding failed"):
                compiler.forward_backward(ids=ids)
        with self.assertRaisesRegex(RuntimeError, "post-compile"):
            compiler.forward_backward(ids=ids)
        with self.assertRaisesRegex(RuntimeError, "post-compile"):
            compiler.add_post_compile_hook(lambda: self.fail("partially initialized"))
        self.assertEqual(model.embed.lookup_calls, 0)
        self.assertIsNone(model.scale.grad)

    def test_vp_lookup_transfers_bf16_rows(self):
        """Send BF16 row values over the owner route.

        Feature: BF16 Host Engram VP staging.
        Description: Route two unique rows to the local owner with mocked collectives.
        Expectation: Value exchange and transfer counters use two bytes per element.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        table.weight = torch.nn.Parameter(torch.empty((8, 2), device="meta"))
        table.bind_planned_shard(
            vp_rank=0, vp_size=2, vp_group=mock_vp_group(2, 0), compute_dtype=torch.bfloat16,
        )
        torch.utils.swap_tensors(table.weight, torch.nn.Parameter(torch.arange(16).float().view(8, 2)))

        with (patch("hyper_parallel.distributed.vocab_parallel.validation.dist.all_reduce"),
              patch("hyper_parallel.distributed.vocab_parallel.routing.exchange_counts",
                    side_effect=lambda counts, _: counts),
              patch("hyper_parallel.distributed.vocab_parallel.routing.ragged_all_to_all",
                    side_effect=lambda tensor, *_: tensor) as exchange):
            values = table(torch.tensor([2, 2, 3]))

        self.assertEqual(values.dtype, torch.bfloat16)
        self.assertEqual(exchange.call_args_list[1].args[0].dtype, torch.bfloat16)
        self.assertEqual(table.host_to_device_bytes, 8)
        self.assertEqual(table.forward_a2a_bytes, 24)

    def test_bf16_engram_forward_and_backward(self):
        """Run the full Host Engram gate with BF16 dense parameters.

        Feature: Native BF16 Host Engram training.
        Description: Convert WKV and gate parameters, then run forward and backward.
        Expectation: Dense gradients are BF16 and sparse row gradients remain FP32.
        """
        assets = {
            "layer_ids": [0], "max_ngram_size": 2, "num_heads": 2,
            "token_map": list(range(6)), "pad_token_id": 0,
            "primes": [[[5, 7]]], "multipliers": [[1, 3]],
        }
        source = torch.nn.Module()
        source.layer_id = 0
        source.hidden_size = 4
        source.hc_mult = 1
        source.eps = 1.0e-6
        source.clamp_value = 1.0e-6
        source.hash_mapping = NgramHashMapping(assets, 0)
        source.logical_num_embeddings = 12
        source.padded_num_embeddings = 16
        source.engram_max_pending_entries = 1000
        source.engram_max_sparse_rows_per_step = 1000
        source.embed = torch.nn.Embedding(16, 3)
        source.wkv = torch.nn.Linear(6, 8, bias=False)
        source.q_weight = torch.nn.Parameter(torch.randn(1, 4))
        source.k_weight = torch.nn.Parameter(torch.randn(1, 4))
        rows = source.embed.weight.detach().clone()
        source.embed.weight = torch.nn.Parameter(torch.empty((16, 3), device="meta"))
        source.engram_storage_backend = "host"
        host = Engram(module=source)
        self.assertEqual(tuple(source.state_dict()), tuple(host.state_dict()))
        host.embed.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        self.assertIn("embed._extra_state", host.state_dict())
        torch.utils.swap_tensors(host.embed.weight, torch.nn.Parameter(rows))
        host._hp_external_state = DeepseekV41HostState(  # pylint: disable=protected-access
            host, {"embed": host.embed}, None,
        )
        apply_model_init_dtype(host, "bfloat16")

        hidden = torch.randn(1, 4, 1, 4, dtype=torch.bfloat16, requires_grad=True)
        output = host(
            hidden,
            torch.tensor([[1, 2, 3, 4]]),
            torch.tensor([[1, 0, 1, 0]]),
            torch.tensor([[1, 1, 1, 0]]),
        )
        output.float().square().mean().backward()
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(host.wkv.weight.grad.dtype, torch.bfloat16)
        self.assertEqual(host.embed.coalesce_pending().dtype, torch.float32)

    def test_ep1_repeated_rows_and_sparse_step(self):
        """Compare repeated Host rows to a dense embedding.

        Feature: VP1 sparse CPU update.
        Description: Gather repeated IDs and apply equal SparseAdam steps.
        Expectation: Coalesced gradients, updated weights, and optimizer moments equal the reference.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        table.bind_planned_shard(vp_rank=0, vp_size=1)
        reference = torch.nn.Embedding(16, 2)
        with torch.no_grad():
            reference.weight.copy_(torch.arange(32, dtype=torch.float32).view(16, 2))
        original_id = id(table.weight)
        with torch.no_grad():
            reference_values = reference.weight.clone()
        torch.utils.swap_tensors(table.weight, torch.nn.Parameter(reference_values))
        self.assertEqual(id(table.weight), original_id)

        ids = torch.tensor([2, 10, 2])
        upstream = torch.tensor([[1.0, 1.0], [0.0, 5.0], [1.0, 3.0]])
        torch.testing.assert_close(table(ids), reference(ids))
        table(ids).backward(upstream)
        reference(ids).backward(upstream)
        sparse = table.coalesce_pending()
        self.assertIsNone(table.weight.grad)
        torch.testing.assert_close(sparse.to_dense(), reference.weight.grad)
        self.assertEqual(sparse.indices()[0].tolist(), [2, 10])

        table.pending = sparse
        table.install_grad()
        sparse_optimizer = torch.optim.SparseAdam([table.weight], lr=0.1)
        dense_optimizer = torch.optim.SparseAdam([reference.weight], lr=0.1)
        reference.weight.grad = reference.weight.grad.to_sparse().coalesce()
        sparse_optimizer.step()
        dense_optimizer.step()
        torch.testing.assert_close(table.weight, reference.weight)
        self.assertEqual(sparse_optimizer.state[table.weight]["step"], dense_optimizer.state[reference.weight]["step"])
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                sparse_optimizer.state[table.weight][key],
                dense_optimizer.state[reference.weight][key],
            )
        table.clear_step()
        self.assertIsNone(table.weight.grad)
        self.assertFalse(table.pending_chunks)

    def test_empty_and_padding(self):
        """Check empty requests and logical padding.

        Feature: Host table ID bounds.
        Description: Query zero IDs and the first padding row.
        Expectation: Empty output succeeds and padding raises IndexError.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        table.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(table.weight, torch.nn.Parameter(torch.zeros(16, 2)))
        self.assertEqual(tuple(table(torch.empty(0, dtype=torch.long)).shape), (0, 2))
        self.assertEqual(table.coalesce_pending()._nnz(), 0)
        with self.assertRaises(IndexError):
            table(torch.tensor([15]))

    def test_sparse_memory_log_counts_only_allocated_moments(self):
        """Distinguish a never-trained table from one frozen after its first update."""
        tables = {}
        for name in ("cold", "live"):
            table = HostEngramTable(source_weight=torch.nn.Parameter(torch.empty(16, 2, device="meta")),
                                    logical_rows=15)
            table.bind_planned_shard(vp_rank=0, vp_size=1)
            torch.utils.swap_tensors(table.weight, torch.nn.Parameter(torch.zeros(16, 2),
                                                                       requires_grad=name == "live"))
            tables[name] = table
        # Automatic foreach selection can initialize torch_npu in this CPU-only test.
        dense = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], foreach=False)
        dense.optimizers_dict = {"dense": dense}
        sparse = torch.optim.SparseAdam([t.weight for t in tables.values()])
        optimizer = HostSparseOptimizerCoordinator(dense, sparse, tables)
        live = tables["live"].weight
        for trainable in (True, False):
            live.requires_grad_(trainable)
            for table in tables.values():
                table.pending = torch.sparse_coo_tensor([[2]], torch.ones(1, 2), table.weight.shape).coalesce()
            optimizer.state = "PREPARED"
            with self.assertLogs(HostSparseOptimizerCoordinator.__module__, level="INFO") as logs:
                optimizer.step()
            self.assertEqual(len(logs.records), 2)
            self.assertRegex(logs.records[0].getMessage(), r"Host Engram cold: .*cpu_weight_moments_bytes=128 ")
            self.assertRegex(logs.records[1].getMessage(), r"Host Engram live: .*cpu_weight_moments_bytes=384 ")
            self.assertNotIn(tables["cold"].weight, sparse.state)
            self.assertEqual(sparse.state[live]["step"], 1)
            optimizer.zero_grad()

    def test_owner_materialization_preserves_trainability(self):
        """Preserve the pre-sharding freeze decision for both owner allocation paths."""
        for load_base_model in (False, True):
            for trainable in (False, True):
                with self.subTest(load_base_model=load_base_model, trainable=trainable):
                    model = torch.nn.Module()
                    weight = torch.nn.Parameter(torch.empty((16, 2), device="meta", dtype=torch.float32))
                    model.embed = HostEngramTable(source_weight=weight, logical_rows=15)
                    model.embed.requires_grad_(trainable)
                    model.embed.bind_planned_shard(vp_rank=0, vp_size=1)
                    state = DeepseekV41HostState(model, {"embed": model.embed}, None)
                    state.materialize(ExternalLoadContext(load_base_model, None, None))
                    self.assertIs(model.embed.weight, weight)
                    self.assertIs(state.parameters["embed.weight"], weight)
                    self.assertEqual(weight.requires_grad, trainable)
                    self.assertEqual(weight.device.type, "cpu")
                    self.assertEqual(weight.dtype, torch.float32)
                    self.assertEqual(model.embed(torch.tensor([2, 2, 3])).requires_grad, trainable)

    def test_pretrained_slice_uses_mapped_key_and_common_alias_policy(self):
        """Check mapped source slices through the shared pretrained loader.

        Feature: Owner-only pretrained materialization.
        Description: Load a mapped safetensors table for VP rank one.
        Expectation: Only valid owner rows load, including when HF aliases name the same target.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        table.weight = torch.nn.Parameter(torch.empty((8, 2), device="meta"))
        table.bind_planned_shard(vp_rank=1, vp_size=2, vp_group=mock_vp_group(2, 1))
        model = torch.nn.Module()
        model.embed = table
        state = DeepseekV41HostState(model, {"embed": table}, None)
        mapping = [WeightRenaming(source_patterns="source.weight", target_patterns="embed.weight")]
        with TemporaryDirectory() as directory:
            source_checkpoint = Path(directory) / "model.safetensors"
            full = torch.arange(30, dtype=torch.float32).reshape(15, 2)
            save_file({"source.weight": full}, source_checkpoint)
            context = ExternalLoadContext(True, directory, mapping)
            result = state.materialize(context)
            self.assertEqual(result.source_keys, frozenset())
            HuggingFaceCheckpointer(weights_mapping=mapping).load(directory, {"model": model})
            expected = torch.zeros((8, 2))
            expected[:7].copy_(full[8:])
            torch.testing.assert_close(table.weight, expected)

            save_file({"source.weight": full, "embed.weight": full.clone()}, source_checkpoint)
            HuggingFaceCheckpointer(weights_mapping=mapping).load(directory, {"model": model})
            torch.testing.assert_close(table.weight, expected)

    def test_full_engram_forward_and_backward_match_device_mode(self):
        """Compare all module outputs and gradients with device Engram.

        Feature: Host versus device Engram module precision.
        Description: Run hashing, segment mask, fusion, and backward identically.
        Expectation: Outputs and dense, input, and row gradients agree.
        """
        assets = {
            "layer_ids": [0], "max_ngram_size": 2, "num_heads": 2,
            "token_map": list(range(6)), "pad_token_id": 0,
            "primes": [[[5, 7]]], "multipliers": [[1, 3]],
        }
        source = torch.nn.Module()
        source.layer_id = 0
        source.hidden_size = 4
        source.hc_mult = 1
        source.eps = 1.0e-6
        source.clamp_value = 1.0e-6
        source.hash_mapping = NgramHashMapping(assets, 0)
        source.logical_num_embeddings = 12
        source.padded_num_embeddings = 16
        source.engram_max_pending_entries = 1000
        source.engram_max_sparse_rows_per_step = 1000
        source.embed = torch.nn.Embedding(16, 3)
        source.wkv = torch.nn.Linear(6, 8, bias=False)
        source.q_weight = torch.nn.Parameter(torch.randn(1, 4))
        source.k_weight = torch.nn.Parameter(torch.randn(1, 4))
        host_source = deepcopy(source)
        weight = host_source.embed.weight.detach().clone()
        host_source.embed.weight = torch.nn.Parameter(torch.empty((16, 3), device="meta"))
        device = Engram(module=source)
        host_source.engram_storage_backend = "host"
        host = Engram(module=host_source)
        host.embed.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(host.embed.weight, torch.nn.Parameter(weight))

        input_ids = torch.tensor([[1, 2, 3, 4]])
        starts = torch.tensor([[1, 0, 1, 0]])
        mask = torch.tensor([[1, 1, 1, 0]])
        hidden_device = torch.randn(1, 4, 1, 4, requires_grad=True)
        hidden_host = hidden_device.detach().clone().requires_grad_()
        device_output = device(hidden_device, input_ids, starts, mask)
        host_output = host(hidden_host, input_ids, starts, mask)
        torch.testing.assert_close(host_output, device_output)
        upstream = torch.randn_like(device_output)
        device_output.backward(upstream)
        host_output.backward(upstream)
        torch.testing.assert_close(hidden_host.grad, hidden_device.grad)
        for name in ("q_weight", "k_weight", "wkv.weight"):
            torch.testing.assert_close(host.get_parameter(name).grad,
                                       device.get_parameter(name).grad)
        torch.testing.assert_close(host.embed.coalesce_pending().to_dense(), device.embed.weight.grad)


    def test_activation_checkpoint_adds_backward_rows_once(self):
        """Count sparse rows once across activation recomputation.

        Feature: Host autograd with activation checkpointing.
        Description: Recompute a repeated-row lookup in backward.
        Expectation: One backward chunk has the exact unrepeated gradient.
        """
        table = HostEngramTable(
            source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
            logical_rows=15,
        )
        table.bind_planned_shard(vp_rank=0, vp_size=1)
        torch.utils.swap_tensors(table.weight, torch.nn.Parameter(torch.ones((16, 2))))
        ids = torch.tensor([2, 2])
        scale = torch.ones((), requires_grad=True)
        # CPU-only tensors make checkpoint fall back to the accelerator autocast
        # device; pin it to CPU so hosts with a broken NPU runtime stay green.
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        result = checkpoint(lambda value: table(ids).sum() * value, scale, use_reentrant=False)
        result.backward()
        self.assertEqual(len(table.pending_chunks), 1)
        torch.testing.assert_close(table.coalesce_pending().values(), torch.tensor([[2.0, 2.0]]))

    def test_random_owner_initialization_is_layer_specific(self):
        """Keep deterministic owner replicas distinct across layers.

        Feature: Host table random materialization.
        Description: Materialize two layers with the same row interval twice.
        Expectation: Layers differ while repeated builds reproduce each layer.
        """
        def make_state() -> DeepseekV41HostState:
            """Build two named Host tables with identical row intervals."""
            model = torch.nn.Module()
            tables = {}
            for layer in ("layer_0", "layer_1"):
                table = HostEngramTable(
                    source_weight=torch.nn.Parameter(torch.empty((16, 2), device="meta")),
                    logical_rows=15,
                )
                table.bind_planned_shard(vp_rank=0, vp_size=1)
                owner = torch.nn.Module()
                owner.embed = table
                setattr(model, layer, owner)
                tables[f"{layer}.embed"] = table
            return DeepseekV41HostState(model, tables, None)

        first = make_state()
        second = make_state()
        context = ExternalLoadContext(False, None, None)
        first.materialize(context)
        second.materialize(context)
        self.assertFalse(torch.equal(first.tables["layer_0.embed"].weight,
                                     first.tables["layer_1.embed"].weight))
        for name in first.tables:
            torch.testing.assert_close(first.tables[name].weight, second.tables[name].weight)
