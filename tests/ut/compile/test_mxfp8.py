# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""Check graph expert payloads without an accelerator or process group."""

import copy
import operator
import unittest
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import fx, nn
from torch.fx.experimental.proxy_tensor import make_fx
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.compile import mxfp8
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.compile.passes.parallel.fsdp_pass import FSDPPass
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.linear.linear import LowPrecisionLinear
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import (
    FP32_MAIN_PARAM_STATE_KEY,
    MIXED_PRECISION_OPTIMIZER_STATE_KEY,
    Float16OptimizerWithFloat16Params,
)
from hyper_parallel.components.quantization.config import GROUP_LIST_COUNTS
from hyper_parallel.components.quantization.functional import strategy_factory
from hyper_parallel.components.quantization.functional.base_gmm_func import _GroupedLinearFunction
from hyper_parallel.components.quantization.functional.base_linear_func import _LinearFunction
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.ops.npu_hifloat8 import _get_hifloat8_npu_ops
from hyper_parallel.components.quantization.ops.npu_mxfp8 import _get_npu_ops
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.replacement import compile_module_replacements
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
from hyper_parallel.trainer.config.parser import load_training_config
from tests.ut.compile.test_fsdp_reshard import _patch_dist


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.grouped_linear = MXFP8GroupedLinear()
        self.weight = nn.Parameter(torch.ones(2, 32, 32, dtype=torch.bfloat16))

    def quantized_parameter_specs(self):
        return (("weight", self.grouped_linear.quantizer, "row"),)


def _payload(value, *, context=None):
    del context
    data = value.to(torch.uint8)
    return SimpleNamespace(row_data=data, row_scale=data[:, :, :1] + 1,
                           col_data=data + 2, col_scale=data[:, :1, :] + 3)


def _mock_gather(payload, degree, group):
    if payload.dtype != torch.uint8 or degree != 2 or group != "shard":
        raise AssertionError("Incorrect AllGather payload or process group")
    return torch.cat([payload, payload + 10])


def _single_axis(weight, *, axis=-1, scale_alg=0):
    raise AssertionError("Single-axis weight quantization survived lowering")


def _block(weight):
    raise AssertionError("Block weight quantization survived lowering")


def _dual_axis(weight, *, scale_alg=0):
    raise AssertionError("Weight quantization survived graph lowering")


class TestGraphMXFP8(unittest.TestCase):
    """Exercise cache ownership, graph rewriting and direction selection."""

    def _use_meta_device(self) -> None:
        """Keep the real operator schemas without caching a simulated A5 beyond this test."""
        probe = patch("torch_npu.npu.get_device_name", return_value="Ascend950DT")
        probe.start()
        self.addCleanup(probe.stop)
        for get_ops in (_get_npu_ops, _get_hifloat8_npu_ops):
            get_ops.cache_clear()
            self.addCleanup(get_ops.cache_clear)

    def test_cache_reuse_and_update(self):
        """The joint graph must read new bytes after optimizer copy-back."""
        model = _Experts()
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
        graph.output(tuple(graph.call_function(operator.getitem, (quant, i)) for i in range(4)))
        gm = fx.GraphModule(model, graph)
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter", side_effect=_payload) as quantize, \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
            weights.lower(gm, model, ["weight"])
            weights.refresh()
            self.assertEqual(quantize.call_count, 1)
            before = weights.shards["weight"].buffer.data_ptr()
            with torch.no_grad():
                model.weight.detach().fill_(7)
            weights.refresh()
            self.assertEqual(quantize.call_count, 2)
            self.assertEqual(weights.shards["weight"].buffer.data_ptr(), before)
            for actual, expected in zip(gm(model.weight), vars(_payload(model.weight)).values()):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(len(gm.state_dict()), 0)

    def test_gather_only_live_directions(self):
        """Forward and backward gather only the byte ranges their GMMs consume."""
        for indices in ((0, 1), (2, 3), (0, 1, 2, 3)):
            with self.subTest(indices=indices):
                model = _Experts()
                model._graph_init_shards = {"weight": SimpleNamespace(shape=(4, 32, 32))}
                weights = mxfp8.GraphMXFP8Weights(model)
                graph = fx.Graph()
                arg = graph.placeholder("weight")
                source = arg
                if len(indices) == 4:
                    source = graph.call_function(torch.ops.prims.convert_element_type.default, (arg, torch.bfloat16))
                gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (source, 2, "shard"))
                gather.meta.update(param_name="weight", comm_type="fsdp_all_gather")
                wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
                quant = graph.call_function(_dual_axis, (wait,), {"scale_alg": 1})
                graph.output(tuple(graph.call_function(operator.getitem, (quant, i)) for i in indices))
                gm = fx.GraphModule(model, graph)
                old_storage = StorageWeakRef(model.weight.untyped_storage())
                with patch.object(model.grouped_linear.quantizer, "quantize_parameter", new=_payload), \
                        patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
                    weights.lower(gm, model, ["weight"])
                self.assertTrue(old_storage.expired())
                self.assertFalse(arg.users)
                self.assertEqual(model.weight._model_init_dtype, torch.bfloat16)
                self.assertEqual(gather.meta["mx_payloads"], tuple(mxfp8._NAMES[i] for i in indices))
                gather.target = _mock_gather
                wait.replace_all_uses_with(gather)
                graph.erase_node(wait)
                gm.recompile()
                full = torch.cat([model.weight, model.weight + 10])
                expected = tuple(vars(_payload(full)).values())
                self.assertEqual(gather.meta["fsdp_unsharded_nbytes"], sum(expected[i].numel() for i in indices))
                for actual, index in zip(gm(model.weight), indices):
                    torch.testing.assert_close(actual, expected[index])

    def test_fsdp_weight_reads_across_forward_and_backward(self) -> None:
        """Reshard saved columns for dX or share one gather with a recomputed weight read."""
        for reshard in (True, False):
            with self.subTest(reshard=reshard):
                model = _Experts()
                weights = mxfp8.GraphMXFP8Weights(model)
                graph = fx.Graph()
                arg = graph.placeholder("weight")
                quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
                rows = tuple(graph.call_function(operator.getitem, (quant, i)) for i in (0, 1))
                forward = graph.call_function(torch.add, rows)
                if not reshard:
                    quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
                    quant.meta["autograd_backward"] = True
                cols = tuple(graph.call_function(operator.getitem, (quant, i)) for i in (2, 3))
                backward = graph.call_function(torch.add, cols)
                backward.meta["autograd_backward"] = True
                graph.output((forward, backward))
                gm = fx.GraphModule(model, graph)
                gm.state_fqns = ["weight"]
                gm.state_is_param = [True]
                gm.num_state_inputs = 1
                config = PassConfig(fsdp_enabled=True, fsdp_degree=2, fsdp_reshard_after_forward=reshard)
                # Without a multi-output schema FX treats every getitem as the same alias slot.
                schema = SimpleNamespace(returns=(None,) * 4, arguments=(), is_mutable=False)
                with _patch_dist(), patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)), \
                        patch.object(_dual_axis, "_schema", schema, create=True), \
                        patch.object(model.grouped_linear.quantizer, "quantize_parameter", new=_payload):
                    weights.mark_weight_reads(gm, gm.state_fqns)
                    FSDPPass().run(gm, config, model=model, fsdp_group_name="shard")
                    weights.lower(gm, model, gm.state_fqns)
                gathers = [n for n in graph.nodes if n.target == torch.ops._c10d_functional.all_gather_into_tensor]
                expected = [mxfp8._NAMES[:2], mxfp8._NAMES[2:]] if reshard else [mxfp8._NAMES]
                self.assertEqual([node.meta["mx_payloads"] for node in gathers], expected)
                self.assertFalse(any(node.target is _dual_axis for node in graph.nodes))

    def test_single_and_block_gather(self):
        """Keep single-axis output indices local and share block-scaled data across directions."""
        for target, kwargs, projections, expected_fields in (
            (_single_axis, {"scale_alg": 1}, (0, 1), (0, 1)),
            (_single_axis, {"axis": -2, "scale_alg": 1}, (0, 1), (2, 3)),
            (_block, {}, (0, 1), (0, 1)),
            (_block, {}, (0, 2), (0, 3)),
            (_block, {}, (0, 1, 2), (0, 1, 3)),
        ):
            with self.subTest(target=target, kwargs=kwargs, projections=projections):
                model = _Experts()
                model._graph_init_shards = {"weight": SimpleNamespace(shape=(4, 32, 32))}
                quantizer = model.grouped_linear.quantizer
                quantizer.enable_2d_quantization = target is _block
                weights = mxfp8.GraphMXFP8Weights(model)
                graph = fx.Graph()
                arg = graph.placeholder("weight")
                gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (arg, 2, "shard"))
                gather.meta.update(param_name="weight", comm_type="fsdp_all_gather")
                wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
                quant = graph.call_function(target, (wait,), kwargs)
                if target is _block:
                    for unused in set(range(3)) - set(projections):
                        graph.call_function(operator.getitem, (quant, unused))
                graph.output(tuple(graph.call_function(operator.getitem, (quant, i)) for i in projections))
                gm = fx.GraphModule(model, graph)
                with patch.object(quantizer, "quantize_parameter", new=_payload), \
                        patch.object(mxfp8, "_SINGLE_AXIS", str(_single_axis)), \
                        patch.object(mxfp8, "_BLOCK", str(_block)):
                    weights.lower(gm, model, ["weight"])
                    model.weight.detach().fill_(4)
                    weights.refresh()
                gather.target = _mock_gather
                wait.replace_all_uses_with(gather)
                graph.erase_node(wait)
                gm.recompile()
                expected = tuple(vars(_payload(torch.cat([model.weight, model.weight + 10]))).values())
                self.assertEqual(gather.meta["mx_payloads"], tuple(mxfp8._NAMES[i] for i in expected_fields))
                nbytes = sum(expected[i].numel() for i in expected_fields)
                self.assertEqual(gather.meta["fsdp_unsharded_nbytes"], nbytes)
                for actual, index in zip(gm(model.weight), expected_fields):
                    torch.testing.assert_close(actual, expected[index])
                if target is _block:
                    self.assertEqual(weights.shards["weight"].buffer.numel(), 2 * 32 * 34)

    def test_native_expert_scheme(self):
        """The shared training recipe selects the named scheme without a model-specific switch."""
        recipe = Path(mxfp8.__file__).parent / "examples/dsv41_graph/train_deepseek_v41_graph_mxfp8.yaml"
        for block in (False, True):
            cfg = load_training_config(recipe)
            cfg.plan_overrides = [rule for rule in cfg.plan_overrides if rule.match.endswith(".experts")]
            schemes = cfg.training.low_precision.dtype_schemes
            schemes["experts_mxfp8"] = replace(schemes["experts_mxfp8"], enable_2d_quantization=block)
            setup = SimpleNamespace(low_precision_config=cfg.training.low_precision)
            normalize_distributed_setup_overrides(setup, cfg)
            for graph in (False, True):
                model = nn.Module()
                model.model = nn.Module()
                model.model.layers = nn.ModuleList([nn.Module()])
                layer = model.model.layers[0]
                layer.mlp = nn.Module()
                layer.mlp.experts = GroupedExperts(config=GroupedExpertsConfig(2, 32, 32, num_layers=1))
                model.bfloat16()
                original = layer.mlp.experts.gate_up_proj
                unrelated = replace(setup.module_replacements[0], precision_family=None)
                with self.assertRaisesRegex(ValueError, "explicit replacement conflict"):
                    compile_module_replacements(model, [unrelated])
                context = build_module_context(setup, graph_compiler=graph)
                with patch.object(strategy_factory, "validate_npu_gmm_runtime"):
                    prepare_model_components(model, context)
                self.assertIs(layer.mlp.experts.gate_up_proj, original)
                self.assertIsInstance(layer.mlp.experts.grouped_linear, MXFP8GroupedLinear)
                self.assertEqual(layer.mlp.experts.quantizer.enable_2d_quantization, block)
                self.assertEqual(len(mxfp8.GraphMXFP8Weights(model).strategies), 2)

    def test_disabled_recipe(self):
        """The same recipe must leave native experts unchanged for a BF16 baseline."""
        recipe = Path(mxfp8.__file__).parent / "examples/dsv41_graph/train_deepseek_v41_graph_mxfp8.yaml"
        cfg = load_training_config(recipe)
        setup = SimpleNamespace(low_precision_config=replace(cfg.training.low_precision, enabled=False))
        normalize_distributed_setup_overrides(setup, cfg)
        self.assertFalse(setup.module_replacements)

    def test_sharded_model_checkpoint(self) -> None:
        """HF export must gather BF16 shards, and loading must preserve registered masters."""
        model = nn.Sequential(_Experts())
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        gm = fx.GraphModule(model, graph)
        with patch.object(model[0].grouped_linear.quantizer, "quantize_parameter", new=_payload), \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
            weights.lower(gm, model, ["0.weight"])

        master = model[0].weight
        master._sharding_spec = SimpleNamespace(placements=())
        full = torch.cat([master.detach().bfloat16(), master.detach().bfloat16() + 1])
        master.chunk_info = SimpleNamespace(global_shape=full.shape)
        with patch.object(CheckpointManager, "_gather_graph_shard", return_value=full) as gather:
            exported = CheckpointManager(model)._gather_full_state_dict(keep_state_dict=True)
        gather.assert_called_once()
        shard, layout, info = gather.call_args.args
        torch.testing.assert_close(shard, master.detach().bfloat16())
        self.assertIs(layout, master._sharding_spec)
        self.assertIs(info, master.chunk_info)
        torch.testing.assert_close(exported["0.weight"], full)

        for module, key in ((model, "0.weight"), (model[0], "weight")):
            state = module.state_dict()
            self.assertEqual(state[key].dtype, torch.bfloat16)
            with self.assertRaisesRegex(ValueError, "assign=False"):
                module.load_state_dict(state, assign=True)
            module.load_state_dict(state)
            self.assertIs(model[0].weight, master)

    def test_shared_master_and_checkpoint(self):
        """Updating or restoring the single FP32 master refreshes the packed weight."""
        model = _Experts()
        leaf = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0, foreach=False)
        chain = ChainedOptimizer(model, {"adamw": leaf})
        chain.defer_parameter_binding()
        optimizer = Float16OptimizerWithFloat16Params(chain, model)
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        gm = fx.GraphModule(model, graph)
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter", side_effect=_payload) as quantize, \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
            weights.lower(gm, model, ["weight"])
            optimizer.bind_parameter_layouts(None)
            self.assertIs(optimizer._main_param_by_fqn["weight"], model.weight)
            self.assertEqual(model.weight.dtype, torch.float32)
            self.assertFalse(any(optimizer.float16_groups))
            model.weight.main_grad = torch.ones_like(model.weight)
            optimizer.step()
            weights.refresh()
            self.assertEqual(quantize.call_count, 2)
            self.assertEqual(quantize.call_args.args[0].dtype, torch.bfloat16)
            self.assertEqual(gm(model.weight).count_nonzero().item(), 0)
            saved = model.state_dict()
            self.assertEqual(saved["weight"].dtype, torch.bfloat16)
            original = model.weight.detach().clone()
            self.assertFalse(torch.equal(original, saved["weight"].float()))
            # Cross an integer boundary so the mock payload changes on the resumed step.
            optimizer.param_groups[0]["lr"] = 0.5
            state = optimizer.state_dict()
            exported = state[MIXED_PRECISION_OPTIMIZER_STATE_KEY][FP32_MAIN_PARAM_STATE_KEY]["weight"]
            self.assertFalse(hasattr(exported, "_graph_quantized_shard"))
            state = copy.deepcopy(state)
            model.weight.main_grad = torch.full_like(model.weight, -2)
            optimizer.step()
            continuous = model.weight.detach().clone()
            model.load_state_dict({"weight": torch.full_like(saved["weight"], 5)})
            weights.refresh()
            self.assertEqual(gm(model.weight).flatten()[0].item(), 5)
            model.load_state_dict(saved)
            optimizer.load_state_dict(state)
            torch.testing.assert_close(model.weight, original, atol=0, rtol=0)
            self.assertEqual(gm(model.weight).count_nonzero().item(), 0)
            model.weight.main_grad = torch.full_like(model.weight, -2)
            optimizer.step()
            torch.testing.assert_close(model.weight, continuous, atol=0, rtol=0)
            torch.testing.assert_close(gm(model.weight), _payload(continuous.bfloat16()).row_data)

    def test_shared_consumer_keeps_bf16(self):
        """Reject incomplete lowering before changing model storage."""
        model = _Experts()
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,), {"scale_alg": 1})
        graph.output((graph.call_function(operator.getitem, (quant, 0)), arg))
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter", side_effect=_payload), \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)), \
                self.assertRaisesRegex(ValueError, "Shared floating-point consumer"):
            weights.lower(fx.GraphModule(model, graph), model, ["weight"])
        self.assertEqual(model.weight.dtype, torch.bfloat16)

    def test_local_block_column_reuses_storage(self):
        """A local column read should not copy a second full block-scaled expert weight."""
        model = _Experts()
        quantizer = model.grouped_linear.quantizer
        quantizer.enable_2d_quantization = True
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        quant = graph.call_function(_block, (graph.placeholder("weight"),))
        graph.output(tuple(graph.call_function(operator.getitem, (quant, index)) for index in (0, 2)))
        gm = fx.GraphModule(model, graph)
        with patch.object(quantizer, "quantize_parameter", new=_payload), patch.object(mxfp8, "_BLOCK", str(_block)):
            weights.lower(gm, model, ["weight"])
        data, scale = gm(model.weight)
        self.assertEqual(data.data_ptr(), weights.shards["weight"].buffer.data_ptr())
        torch.testing.assert_close(scale, _payload(model.weight).col_scale)
        self.assertNotIn(torch.ops.aten.cat.default, [node.target for node in graph.nodes])

    def test_padded_expert_shards_rejected_before_quantization(self):
        """Padded expert rows cannot be concatenated as if each rank had a full shard."""
        model = _Experts()
        model._graph_init_shards = {"weight": SimpleNamespace(shape=(3, 32, 32))}
        weights = mxfp8.GraphMXFP8Weights(model)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (arg, 2, "shard"))
        gather.meta.update(param_name="weight", comm_type="fsdp_all_gather")
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        quant = graph.call_function(_dual_axis, (wait,), {"scale_alg": 1})
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter") as quantize, \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)):
            with self.assertRaisesRegex(ValueError, "weight: .*even dim-0 shards"):
                weights.lower(fx.GraphModule(model, graph), model, ["weight"])
            quantize.assert_not_called()
        self.assertEqual(model.weight.dtype, torch.bfloat16)

    def test_rank_major_unpack(self):
        """Pack distinct ranks and check directional data and scales independently."""
        model = _Experts()
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter", side_effect=_payload):
            shard = mxfp8._Shard.create(model.weight, model.grouped_linear.quantizer)
        full = torch.cat([model.weight, model.weight + 10])
        target = tuple(vars(_payload(full)).values())
        for first, end in ((0, 2), (2, 4), (0, 4)):
            fields = shard.fields[first:end]
            start = sum(f[2] for f in shard.fields[:first])
            size = sum(f[2] for f in fields)
            local = shard.buffer.narrow(0, start, size)
            result = mxfp8._unpack(torch.cat([local, local + 10]), 2, fields, tuple(range(first, end)), 4)
            for index, value in enumerate(result):
                if first <= index < end:
                    torch.testing.assert_close(value, target[index])
                else:
                    self.assertIsNone(value)

    def test_weight_scale_algorithm(self):
        """Reject an omitted scale algorithm when the persistent weights use CUBALS."""
        model = _Experts()
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        quant = graph.call_function(_dual_axis, (arg,))
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        with patch.object(model.grouped_linear.quantizer, "quantize_parameter", new=_payload), \
                patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)), \
                self.assertRaisesRegex(ValueError, "quantization parameters"):
            mxfp8.GraphMXFP8Weights(model).lower(fx.GraphModule(model, graph), model, ["weight"])
        self.assertEqual(model.weight.dtype, torch.bfloat16)

    @unittest.skipUnless(hasattr(torch.ops.npu, "npu_dynamic_block_mx_quant"), "requires torch_npu MXFP8 Meta ops")
    def test_grouped_gmm_meta(self):
        """Trace the real NPU schemas without an accelerator and replay forward, dX and dW."""
        self._use_meta_device()
        inputs = torch.empty(96, 64, dtype=torch.bfloat16, device="meta", requires_grad=True)
        counts = torch.empty(2, dtype=torch.int64, device="meta")

        def joint(weight, x, groups, strategy):
            y = _GroupedLinearFunction.apply(x, weight, groups, strategy, GROUP_LIST_COUNTS)
            dx, dw = torch.autograd.grad(y, (x, weight), torch.ones_like(y))
            return y, dx, dw

        for block in (False, True):
            with self.subTest(block=block):
                expert = _Experts()
                expert.weight = nn.Parameter(torch.empty(2, 128, 64, dtype=torch.bfloat16, device="meta"))
                expert.grouped_linear.quantizer.enable_2d_quantization = block
                weights = mxfp8.GraphMXFP8Weights(expert)
                with weights.trace():
                    trace = partial(joint, strategy=expert.grouped_linear)
                    gm = make_fx(trace)(expert.weight, inputs, counts)
                gm.graph.eliminate_dead_code()
                weights.lower(gm, expert, ["weight"])
                ops = [str(node.target) for node in gm.graph.nodes]
                self.assertEqual(ops.count("npu.npu_grouped_matmul.default"), 3)
                self.assertEqual(ops.count("npu.npu_grouped_dynamic_mx_quant.default"), 2)
                self.assertEqual(ops.count(mxfp8._SINGLE_AXIS), 2)
                self.assertNotIn(mxfp8._DUAL_AXIS, ops)
                self.assertNotIn(mxfp8._BLOCK, ops)
                y, dx, dw = gm(expert.weight, inputs, counts)
                self.assertEqual((y.shape, dx.shape, dw.shape), ((96, 128), inputs.shape, expert.weight.shape))
                self.assertTrue(all(t.dtype == torch.bfloat16 for t in (y, dx, dw)))

    def test_recipe_keeps_validity_mask_across_batches(self) -> None:
        """Keep a fixed graph input signature with and without sample-level alignment padding."""
        recipe = Path(mxfp8.__file__).parent / "examples/dsv41_graph/train_deepseek_v41_graph_mxfp8.yaml"
        collate = load_training_config(recipe).dataloader.collate_fn.build(max_seq_len=4)
        full = collate([{"input_ids": torch.arange(4), "labels": torch.arange(4)}])
        padded = collate([{"input_ids": torch.arange(2), "labels": torch.arange(2),
                           "token_valid_mask": torch.tensor([True, False])}])
        self.assertEqual(full.keys(), padded.keys())
        torch.testing.assert_close(full["token_valid_mask"], torch.ones(1, 4, dtype=torch.bool))
        torch.testing.assert_close(padded["token_valid_mask"], torch.tensor([[True, False, False, False]]))

    def test_attention_recipe(self):
        """The training recipe selects the native CSA2 projections and three independent cache policies."""
        recipe = Path(mxfp8.__file__).parent / "examples/dsv41_graph/train_deepseek_v41_graph_mxfp8.yaml"
        cfg = load_training_config(recipe)
        policy = cfg.training.low_precision
        setup = SimpleNamespace(low_precision_config=policy)
        normalize_distributed_setup_overrides(setup, cfg)
        self.assertEqual(policy.active_direct_formats(), {"main_kv", "swa_kv", "indexer_qk"})
        attn = next(rule for rule in setup.module_replacements if rule.match[0].endswith(".self_attn"))
        self.assertEqual(attn.static_arguments["linear_format"], "mxfp8")
        self.assertEqual(set(attn.static_arguments["quantized_linears"]),
                         {"q_b_proj", "kv_proj", "o_b_proj", "indexer.q_b_proj"})

    def test_mxfp8_linear_shard_alignment(self):
        """Reject a shard boundary that would split the two packed E8M0 scale slots."""
        model = LowPrecisionLinear(64, 320, bias=False, strategy=MXFP8LinearStrategy()).bfloat16()
        weights = mxfp8.GraphMXFP8Weights(model)
        model.weight.data = model.weight.detach()[:160].clone()
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (arg, 2, "shard"))
        gather.meta.update(param_name="weight", comm_type="fsdp_all_gather")
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        quant = graph.call_function(_dual_axis, (wait,), {"scale_alg": 1})
        graph.output(graph.call_function(operator.getitem, (quant, 0)))
        with patch.object(mxfp8, "_DUAL_AXIS", str(_dual_axis)), self.assertRaisesRegex(ValueError, "64 rows"):
            weights.lower(fx.GraphModule(model, graph), model, ["weight"])
        self.assertEqual(model.weight.dtype, torch.bfloat16)

    def test_local_hif8_scale_alignment(self) -> None:
        """Read an FP32 scale after an odd-sized HiF8 matrix without copying the matrix."""
        matrix = torch.arange(15, dtype=torch.int8).reshape(3, 5)
        scale = torch.tensor([0.125], dtype=torch.float32)
        packed = torch.cat([matrix.view(torch.uint8).flatten(), scale.view(torch.uint8)])
        fields = (((3, 5), matrix.dtype, 15), ((1,), scale.dtype, 4))
        actual, factor = mxfp8._unpack(packed, 1, fields, (0, 1), 2)
        torch.testing.assert_close(actual, matrix)
        self.assertEqual(actual.data_ptr(), packed.data_ptr())
        torch.testing.assert_close(factor, scale)

    def test_hif8_linear_shared_scale(self):
        """Reduce the full matrix maximum on the FSDP group at setup and refresh."""
        model = LowPrecisionLinear(32, 64, bias=False, strategy=HiFloat8LinearStrategy()).bfloat16()
        weights = mxfp8.GraphMXFP8Weights(model)
        model.weight.data = torch.ones(32, 32, dtype=torch.bfloat16)
        graph = fx.Graph()
        arg = graph.placeholder("weight")
        gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (arg, 2, "shard"))
        gather.meta.update(param_name="weight", comm_type="fsdp_all_gather")
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        quantizer = model.strategy.weight_quantizer
        quant = graph.call_function(_dual_axis, (wait,), {"quant_mode": "pertensor", "dst_type_max": quantizer.fp8_max})
        graph.output(tuple(graph.call_function(operator.getitem, (quant, i)) for i in range(2)))
        gm = fx.GraphModule(model, graph)

        change_masks = []

        def reduce_max(value, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            self.assertIs(group, process_group)
            if value.ndim == 0:
                value.fill_(7)
            else:
                self.assertEqual(value.dtype, torch.int32)
                change_masks.append(value.tolist())

        def dynamic_quant(value, **kwargs):
            self.assertEqual(kwargs["quant_mode"], "pertensor")
            return value.to(torch.int8), value.amax().float().reshape(1)

        process_group = object()
        ops = SimpleNamespace(dynamic_quant=dynamic_quant)
        with patch.object(mxfp8, "_HIF8", str(_dual_axis)), \
                patch.object(quantizer, "_npu_ops", ops), \
                patch.object(mxfp8, "_resolve_process_group", return_value=process_group), \
                patch.object(torch.distributed, "all_reduce", side_effect=reduce_max) as reduce:
            weights.lower(gm, model, ["weight"])
            weights.refresh()
            self.assertEqual(reduce.call_count, 2)
            model.weight.detach().fill_(3)
            weights.refresh()
            self.assertEqual(change_masks, [[0], [1]])
            self.assertEqual(reduce.call_count, 4)
        gather.target = _mock_gather
        wait.replace_all_uses_with(gather)
        graph.erase_node(wait)
        gm.recompile()
        data, scale = gm(model.weight)
        self.assertEqual(data.shape, (64, 32))
        self.assertEqual(data[0, 0].item(), 3)
        self.assertEqual(data[-1, 0].item(), 13)
        self.assertEqual(scale.shape, (1,))
        self.assertEqual(scale.item(), 7)
        self.assertEqual(gather.meta["fsdp_unsharded_nbytes"], 2 * (32 * 32 + 4))

    @unittest.skipUnless(hasattr(torch.ops.npu, "npu_quant_matmul"), "requires torch_npu Meta ops")
    def test_linear_meta(self):
        """Keep activation and gradient quantizers in the graph and lower only the weight."""
        self._use_meta_device()

        def joint(weight, x, strategy):
            y = _LinearFunction.apply(x, weight, strategy)
            dx, dw = torch.autograd.grad(y, (x, weight), torch.ones_like(y))
            return y, dx, dw

        for strategy, op in ((MXFP8LinearStrategy(), mxfp8._DUAL_AXIS), (HiFloat8LinearStrategy(), mxfp8._HIF8)):
            with self.subTest(op=op):
                linear = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16, device="meta")
                model = LowPrecisionLinear.from_linear(linear, strategy=strategy)
                x = torch.empty(96, 64, dtype=torch.bfloat16, device="meta", requires_grad=True)
                weights = mxfp8.GraphMXFP8Weights(model)
                with weights.trace():
                    gm = make_fx(partial(joint, strategy=strategy))(model.weight, x)
                self.assertFalse(strategy.trace_weight_quantization)
                weights.lower(gm, model, ["weight"])
                ops = [str(node.target) for node in gm.graph.nodes]
                self.assertEqual(ops.count(op), 2)
                self.assertEqual(ops.count("npu.npu_quant_matmul.default"), 3)
                y, dx, dw = gm(model.weight, x)
                self.assertEqual((y.shape, dx.shape, dw.shape), ((96, 128), x.shape, model.weight.shape))

    def test_trace_is_scoped(self):
        """An aborted capture cannot change the eager weight contract."""
        model = _Experts()
        weights = mxfp8.GraphMXFP8Weights(model)
        with self.assertRaisesRegex(RuntimeError, "capture failed"), weights.trace():
            self.assertTrue(model.grouped_linear.trace_weight_quantization)
            raise RuntimeError("capture failed")
        with self.assertRaisesRegex(TypeError, "must be prepared"):
            model.grouped_linear.quantize_weight(model.weight, rowwise=True, colwise=False)

    def test_invalid_model(self):
        """Never silently run an unquantized or misaligned expert."""
        with self.assertRaisesRegex(ValueError, "at least one"):
            mxfp8.GraphMXFP8Weights(nn.Linear(2, 3))
        model = _Experts()
        model.weight = nn.Parameter(torch.ones(2, 32, 17, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "block-aligned"):
            mxfp8.GraphMXFP8Weights(model)
