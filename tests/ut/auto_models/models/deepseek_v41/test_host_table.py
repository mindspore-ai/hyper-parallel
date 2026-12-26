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
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint
from safetensors.torch import save_file

from hyper_parallel.components.modules.engram import EngramModule, NgramHashMapping, Engram
from hyper_parallel.components.checkpoint.weight_conversion import WeightRenaming
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.modules.engram.host_engram import HostEngramModule
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import DeepseekV41HostState
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.models._transformers.model_builder import (
    _validate_external_state_build,
    _validate_optimize_dtype,
    apply_model_init_dtype,
    validate_model_init_dtype,
)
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
        setup = SimpleNamespace(fp32_main_params=False, strategy_config=manager.config)
        _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)
        _validate_external_state_build(object(), False, setup, None, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "does not support torch.compile"):
            _validate_external_state_build(object(), True, setup, None, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "bfloat16 reduction policy"):
            precision.cast_forward_inputs = True
            _validate_external_state_build(object(), False, setup, None, torch.bfloat16)
        precision.cast_forward_inputs = False
        with self.assertRaisesRegex(ValueError, "bfloat16 reduction policy"):
            precision.reduce_dtype = "float32"
            _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)

        with self.assertRaisesRegex(ValueError, "bfloat16 reduction policy"):
            _validate_external_state_build(object(), False, setup, None, torch.bfloat16)

        setup.fp32_main_params = True
        _validate_external_state_build(object(), False, setup, manager, torch.float32)
        with self.assertRaisesRegex(ValueError, "float32 with fp32 main parameters"):
            _validate_external_state_build(object(), False, setup, manager, torch.bfloat16)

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
        host = HostEngramModule(module=source)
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
        device = EngramModule(module=source)
        host = Engram(module=host_source, engram_storage_backend="host")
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
