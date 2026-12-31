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
"""Unit tests for ``hyper_parallel.compile.passes.parallel.fsdp_pass.FSDPPass``.

Covers the execution-layer contract of the pass (previously exercised only at
pipeline-assembly level in ``test_pass_pipeline``):

``run`` guards:
1. Early-returns (graph + live model untouched) when distributed is not
   initialized, and when ``world_size == 1``.
2. Raises ``ValueError`` when the caller omits the live ``model=`` kwarg
   (sharding cannot proceed without it).

``run`` happy path:
3. With ``fsdp_degree`` from the config, shards the live model's params in
   place (dim 0) and inserts AllGather / ReduceScatter / wait_tensor nodes
   into the graph; returns the same graph_module.
4. Pad-shards non-divisible dense parameters, reduces replicated fallbacks,
   and keeps expert communication on its independent EDP group.
5. Uses ``pass_config.fsdp_degree`` over ``world_size`` (a TP+FSDP hybrid
   where the FSDP group is a proper sub-group of the world).

Pure helpers:
6. ``_param_belongs_to_fsdp_module`` matches via exact FQN and wildcard
   pattern; a top-level parameter (no module ancestor) is never matched.
7. ``_get_parent_module_fqn`` strips the trailing parameter leaf.
8. ``_build_trainable_state_indices`` skips buffers and frozen params,
   mirroring the tracer; falls back to all-state when the model is absent.

No real distributed communication happens at pass time: collectives are
inserted as FX nodes only, so ``torch.distributed`` is mocked throughout.
"""

import operator
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import MagicMock, call, patch


import torch
from torch import fx, nn
from torch._subclasses import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.gradient_accumulation import GradientWindow, mark_full_gradients
from hyper_parallel.compile.graph_shard_init import GraphInitShard
from hyper_parallel.compile.mixed_precision import GraphMixedPrecision
from hyper_parallel.compile.pass_config import GradientReduction, PassConfig
from hyper_parallel.compile.passes.bucketing.bucketing_pass import (
    FsdpBucketingPass,
    apply_rs_buckets,
)
from hyper_parallel.compile.passes.bucketing.planner import plan_unit_reduce_scatters
from hyper_parallel.compile.passes.parallel.fsdp_pass import (
    FSDPPass, FsdpParamSpec, FsdpPlan, SourceGradientReductionPass,
    _GradReductionInfo, _PaddedParam,
)
from hyper_parallel.compile.tracer.graph_tracer import trace_model_graph
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import MeshContext
from tests.torch.compile._fsdp_gradient import SavedBindingLoss, SavedWeightLoss
from tests.torch.compile._fsdp_replay import (
    ReplayCommunication, compare_windows, expected_events, logical_shard, shard_abs_max,
)

_DIST_PATH = "hyper_parallel.compile.passes.parallel.fsdp_pass.dist"
_RESOLVE_PG_PATH = (
    "hyper_parallel.compile.passes.parallel.fsdp_pass._resolve_process_group"
)


@contextmanager
def _patch_dist(
    world_size: int = 2, rank: int = 0, initialized: bool = True
) -> Iterator[MagicMock]:
    """Patch ``dist`` inside ``fsdp_pass`` with a stub returning the given values.

    The pass only calls ``dist.is_initialized`` / ``dist.get_world_size`` /
    ``dist.get_rank`` at pass time (collectives are FX nodes, never executed),
    so a single MagicMock covers every call.  ``_resolve_process_group`` is
    patched as well so ``_shard_live_model_params`` can resolve the FSDP group
    name without a real process group being registered.
    """
    mock_dist = MagicMock()
    mock_dist.is_initialized.return_value = initialized
    mock_dist.get_world_size.return_value = world_size
    mock_dist.get_rank.return_value = rank
    mock_pg = MagicMock()
    with patch(_DIST_PATH, mock_dist), patch(_RESOLVE_PG_PATH, return_value=mock_pg):
        yield mock_dist


def _count_targets(gm: fx.GraphModule, needle: str) -> int:
    """Count ``call_function`` nodes whose ``str(target)`` contains ``needle``."""
    return sum(
        1 for n in gm.graph.nodes if n.op == "call_function" and needle in str(n.target)
    )


def _reduce_ops(gm: fx.GraphModule, needle: str) -> list:
    """Return the reduce-op arg (``args[1]``) of every matching collective node."""
    return [
        n.args[1]
        for n in gm.graph.nodes
        if n.op == "call_function" and needle in str(n.target)
    ]


def _waited_rs_ar_chain(gm: fx.GraphModule) -> int:
    """Count ``all_reduce`` nodes whose input is a waited ``reduce_scatter``.

    HSDP reduce-scatters on the ``fsdp`` group and all-reduces on the
    ``dp_replicate`` group; those run on different process-group streams, so the
    all_reduce must consume a *waited* reduce_scatter output, not the raw async
    tensor (else it could read a partially written shard).
    """
    count = 0
    for node in gm.graph.nodes:
        if node.op != "call_function" or "all_reduce" not in str(node.target):
            continue
        inp = node.args[0]
        if not (isinstance(inp, fx.Node) and "wait_tensor" in str(inp.target)):
            continue
        rs_node = inp.args[0]
        if isinstance(rs_node, fx.Node) and "reduce_scatter_tensor" in str(
            rs_node.target
        ):
            count += 1
    return count


def _linear_joint_graph() -> fx.GraphModule:
    """Build a minimal joint-graph stub for an ``nn.Linear(4, 4)`` model.

    State placeholders (``weight``, ``bias``) lead, then user inputs
    (``x``, ``grad_weight``, ``grad_bias``); output is
    ``[loss, grad_weight, grad_bias]``. The loss depends on both params so
    AllGather user-rewiring is exercised. ``state_fqns`` /
    ``state_is_param`` / ``num_state_inputs`` mirror what
    ``trace_model_graph`` attaches to the real traced GraphModule.
    """
    g = fx.Graph()
    weight = g.placeholder("weight")
    bias = g.placeholder("bias")
    x = g.placeholder("x")
    mm = g.call_function(torch.matmul, args=(weight, x))
    loss = g.call_function(torch.add, args=(mm, bias))
    grad_w = g.placeholder("grad_weight")
    grad_b = g.placeholder("grad_bias")
    g.output([loss, grad_w, grad_b])
    gm = fx.GraphModule({}, g)
    gm.state_fqns = ["weight", "bias"]
    gm.state_is_param = [True, True]
    gm.num_state_inputs = 2
    return gm


class _OddParam(nn.Module):
    """Model with a single param whose dim 0 is not divisible by 2."""

    def __init__(self) -> None:
        """Initialize the non-divisible parameter ``odd``."""
        super().__init__()
        self.odd = nn.Parameter(torch.zeros(3, 4))


class _FrozenParam(nn.Module):
    """Model with one trainable and one frozen FSDP-eligible parameter."""

    def __init__(self) -> None:
        """Initialize the trainable and frozen parameters (both [4, 4])."""
        super().__init__()
        self.trainable = nn.Parameter(torch.zeros(4, 4))
        self.frozen = nn.Parameter(torch.zeros(4, 4), requires_grad=False)


def _frozen_joint_graph() -> fx.GraphModule:
    """Joint-graph stub for ``_FrozenParam``.

    Both params lead as state placeholders and both are read by the forward,
    but the frozen one has no gradient counterpart (the tracer only emits
    grads for ``requires_grad`` params) — output is ``[loss, grad_trainable]``.
    """
    g = fx.Graph()
    trainable = g.placeholder("trainable")
    frozen = g.placeholder("frozen")
    x = g.placeholder("x")
    mm = g.call_function(torch.matmul, args=(trainable, x))
    loss = g.call_function(torch.add, args=(mm, frozen))
    grad_t = g.placeholder("grad_trainable")
    g.output([loss, grad_t])
    gm = fx.GraphModule({}, g)
    gm.state_fqns = ["trainable", "frozen"]
    gm.state_is_param = [True, True]
    gm.num_state_inputs = 2
    return gm


def _odd_joint_graph() -> fx.GraphModule:
    """Joint-graph stub for ``_OddParam`` (state = ``odd`` only).

    ``odd`` is read by the forward so the pass has a live parameter to gather —
    an unused placeholder is treated as dead and skipped.
    """
    g = fx.Graph()
    odd = g.placeholder("odd")
    x = g.placeholder("x")
    mm = g.call_function(torch.matmul, args=(odd, x))
    loss = g.call_function(torch.sum, args=(mm,))
    grad_odd = g.placeholder("grad_odd")
    g.output([loss, grad_odd])
    gm = fx.GraphModule({}, g)
    gm.state_fqns = ["odd"]
    gm.state_is_param = [True]
    gm.num_state_inputs = 1
    return gm


class _MixedState(nn.Module):
    """Model with a trainable param, a frozen param, and a buffer."""

    def __init__(self) -> None:
        """Initialize trainable and frozen params plus a buffer."""
        super().__init__()
        self.trainable = nn.Parameter(torch.zeros(2, 2))
        self.frozen = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
        self.register_buffer("buf", torch.zeros(2))


class _WrappedPlusRootParam(nn.Module):
    """Model with a named submodule plus a root-level parameter.

    ``lin`` is a named submodule; ``extra`` sits directly on the root, where it
    has no module ancestor. FSDPPass shards every trainable parameter, so both
    are covered by the graph and the live model.
    """

    def __init__(self) -> None:
        """Initialize the wrap-eligible submodule and the root-level param."""
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.extra = nn.Parameter(torch.zeros(2, 2))


def _lin_bias_extra_joint_graph() -> fx.GraphModule:
    """Joint-graph stub for ``_WrappedPlusRootParam``.

    State placeholders (``lin_weight``, ``lin_bias``, ``extra``) lead, then
    user inputs; output is ``[loss, grad_lin_weight, grad_lin_bias,
    grad_extra]``. ``state_fqns`` holds the real FQNs (with dots) that
    ``FSDPPass`` matches against the plan; the placeholder names themselves
    must stay dot-free because codegen turns them into Python parameter names.
    """
    g = fx.Graph()
    lw = g.placeholder("lin_weight")
    lb = g.placeholder("lin_bias")
    extra = g.placeholder("extra")
    x = g.placeholder("x")
    mm = g.call_function(torch.matmul, args=(lw, x))
    loss = g.call_function(torch.add, args=(mm, lb))
    grad_lw = g.placeholder("grad_lin_weight")
    grad_lb = g.placeholder("grad_lin_bias")
    grad_extra = g.placeholder("grad_extra")
    g.output([loss, grad_lw, grad_lb, grad_extra])
    gm = fx.GraphModule({}, g)
    gm.state_fqns = ["lin.weight", "lin.bias", "extra"]
    gm.state_is_param = [True, True, True]
    gm.num_state_inputs = 3
    return gm


class TestFSDPPassRunGuards(unittest.TestCase):
    """``FSDPPass.run`` early-returns and raises on bad preconditions."""

    def test_run_skips_when_dist_not_initialized(self):
        """Test the pass early-returns when ``dist`` is not initialized."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        before_w = tuple(model.weight.shape)
        before_b = tuple(model.bias.shape)

        with _patch_dist(initialized=False):
            result = pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertIs(result, gm, "skipped run should return the same graph_module")
        self.assertEqual(
            tuple(model.weight.shape),
            before_w,
            (
                f"uninitialized dist must not shard the model, "
                f"weight shape={tuple(model.weight.shape)} expected={before_w}"
            ),
        )
        self.assertEqual(
            tuple(model.bias.shape),
            before_b,
            (
                f"uninitialized dist must not shard the model, "
                f"bias shape={tuple(model.bias.shape)} expected={before_b}"
            ),
        )
        self.assertEqual(
            _count_targets(gm, "all_gather_into_tensor"),
            0,
            "skipped run must not insert any AllGather nodes",
        )

    def test_run_skips_when_world_size_one(self):
        """Test the pass early-returns when ``world_size == 1``."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        before_w = tuple(model.weight.shape)

        with _patch_dist(world_size=1, initialized=True):
            result = pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertIs(result, gm, "single-card run should return the same graph_module")
        self.assertEqual(
            tuple(model.weight.shape),
            before_w,
            (
                f"world_size=1 must not shard the model, "
                f"weight shape={tuple(model.weight.shape)} expected={before_w}"
            ),
        )
        self.assertEqual(
            _count_targets(gm, "all_gather_into_tensor"),
            0,
            "single-card run must not insert any AllGather nodes",
        )

    def test_run_raises_when_model_kwarg_missing(self):
        """Test the pass raises ``ValueError`` when ``model=`` is not passed.

        The pass needs the live model to shard parameters in place; omitting
        it must fail loudly rather than silently doing nothing.
        """
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()

        with _patch_dist(world_size=2, initialized=True):
            with self.assertRaises(ValueError) as ctx:
                pas.run(gm, cfg, fsdp_group_name="fsdp")

        self.assertIn(
            "model",
            str(ctx.exception),
            f"error should mention the missing model kwarg, got: {ctx.exception}",
        )


class _LocalCollectives(TorchDispatchMode):
    """Simulate two identical ranks without initializing a process group."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops._c10d_functional.all_gather_into_tensor.default:
            return torch.cat([args[0], args[0]])
        if func == torch.ops._c10d_functional.reduce_scatter_tensor.default:
            return args[0].chunk(2)[0].clone()
        if func == torch.ops._c10d_functional.wait_tensor.default:
            return args[0]
        return func(*args, **(kwargs or {}))


class TestFSDPPassRunSharding(unittest.TestCase):
    """``FSDPPass.run`` shards the live model and inserts collectives."""

    @staticmethod
    def _view_window(loss, model=None):
        if model is None:
            model = nn.Module()
        model.weight = nn.Parameter(torch.ones(2))
        joint = trace_model_graph(model, loss, {})
        module = joint.graph_module
        mark_full_gradients(module)
        with _patch_dist():
            FSDPPass().run(module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp",
                           gradient_reductions={"weight": GradientReduction("sum", 1)})
        return model, GradientWindow(module, joint.param_names, set(), True, False, False)

    def test_tensor_rebinding_edges(self) -> None:
        """Both tensor overloads share the source storage even with keyword arguments."""
        graph = fx.Graph()
        temp = graph.placeholder("temp")
        source = graph.placeholder("source")
        for target, extra in ((torch.ops.aten.set_.source_Tensor, {}),
                              (torch.ops.aten.set_.source_Tensor_storage_offset, {"storage_offset": 0, "size": [2]})):
            for keyword in (False, True):
                with self.subTest(target=target, keyword=keyword):
                    args = (temp,) if keyword else (temp, source)
                    kwargs = dict(extra, source=source) if keyword else extra
                    op = graph.call_function(target, args, kwargs)
                    self.assertTrue(FSDPPass._propagates_alias(op, source))
                    self.assertTrue(FSDPPass._propagates_alias(op, temp))
                    self.assertFalse(FSDPPass._cloneable(op))
        add = graph.call_function(torch.ops.aten.add_.Tensor, (temp, source))
        self.assertFalse(FSDPPass._propagates_alias(add, source))

    def test_functional_set_source(self) -> None:
        """Functional set shares source storage while the out overload copies into out."""
        graph = fx.Graph()
        temp = graph.placeholder("temp")
        source = graph.placeholder("source")
        out = graph.placeholder("out")
        binding = graph.call_function(torch.ops.aten.set.source_Tensor, (temp,), {"source": source})
        copy = graph.call_function(torch.ops.aten.set.source_Tensor_out, (temp, source), {"out": out})
        self.assertTrue(FSDPPass._propagates_alias(binding, source))
        self.assertFalse(FSDPPass._propagates_alias(binding, temp))
        self.assertFalse(FSDPPass._propagates_alias(copy, source))
        self.assertTrue(FSDPPass._propagates_alias(copy, out))

    def test_functional_set_rematerializes_source(self) -> None:
        """Each multiply must read the live gather for its own phase."""
        def loss(module):
            with torch.no_grad():
                temp = torch.ops.aten.set.source_Tensor(torch.empty_like(module.weight), module.weight)
            return (temp * module.weight).sum()

        model, window = self._view_window(loss)
        for variant in window.variants.values():
            nodes = list(variant.graph.nodes)
            forward, backward = [n for n in nodes if n.target is torch.ops.aten.set.source_Tensor]
            for binding, suffix in ((forward, ""), (backward, "_backward")):
                wait = binding.args[1]
                self.assertEqual(wait.args[0].meta["comm_type"], f"fsdp_all_gather{suffix}")
                read, = [n for n in binding.users if n.target is torch.ops.aten.mul.Tensor]
                free, = [n for n in nodes if n.meta.get("comm_type") == f"fsdp_reshard_free{suffix}"]
                self.assertIs(free.args[0], wait)
                self.assertTrue(wait < binding < read < free)
        self._check_view_updates(model, window, 2)

    def test_functional_set_two_sharded_inputs(self) -> None:
        """Both inputs of each set must survive the binding regardless of registration order."""
        def loss(module):
            with torch.no_grad():
                temp = torch.ops.aten.set.source_Tensor(module.a, module.w)
            return module.a.sum() + (temp * module.w).sum()

        def late_metric(module):
            root = SavedBindingLoss.apply(module.a, module.w)
            return root, {"aux": module.a[:].square().sum()}

        for names, objective in ((("a", "w"), loss), (("w", "a"), loss), (("a", "w"), late_metric)):
            with self.subTest(names=names, objective=objective.__name__):
                model = nn.Module()
                for name in names:
                    model.register_parameter(name, nn.Parameter(torch.ones(4 if name == "a" else 2)))
                joint = trace_model_graph(model, objective, {})
                module = joint.graph_module
                mark_full_gradients(module)
                with _patch_dist():
                    FSDPPass().run(module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp",
                                   gradient_reductions={name: GradientReduction("sum", 1) for name in names})
                window = GradientWindow(module, joint.param_names, set(), True, False, False)
                for variant in window.variants.values():
                    nodes = list(variant.graph.nodes)
                    bindings = [n for n in nodes if n.target is torch.ops.aten.set.source_Tensor]
                    self.assertEqual(len(bindings), 2)
                    for binding in bindings:
                        self.assertEqual(len(binding.all_input_nodes), 2)
                        for wait in binding.all_input_nodes:
                            self.assertEqual(wait.target, torch.ops._c10d_functional.wait_tensor)
                            free, = [n for n in wait.users
                                     if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
                            self.assertTrue(wait < binding < free, f"Expected {wait} < {binding} < {free}, got {nodes}")
                    if objective is late_metric:
                        other = bindings[0].args[0]
                        view, = [n for n in other.users if n.target is torch.ops.aten.slice.Tensor]
                        read, = [n for n in view.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                        release, = [n for n in other.users
                                    if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
                        self.assertTrue(other < view < read < release, str(variant.graph))
                optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
                losses = (5, 3.5625) if objective is late_metric else (6, 4.125)
                for step, (grad_w, new_a, new_w) in enumerate(((2, 0.75, 0.75), (1.5, 0.5, 0.5625))):
                    for last in (False, True):
                        window.last = last
                        with torch.no_grad(), _LocalCollectives():
                            actual, *metrics = window.run(dict(model.named_parameters()), list(model.parameters()))
                        if objective is late_metric:
                            self.assertEqual([m.item() for m in metrics], [(4, 2.25)[step]])
                        self.assertEqual(actual.item(), losses[step])
                        if not last:
                            self.assertTrue(all(param.grad is None for param in model.parameters()))
                    self.assertEqual(model.a.grad.tolist(), [2, 2])
                    self.assertEqual(model.w.grad.item(), grad_w)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    self.assertEqual(model.a.tolist(), [new_a, new_a])
                    self.assertEqual(model.w.item(), new_w)

    def test_rebound_weight_stays_live(self) -> None:
        """The backward multiply reads the same temporary without replaying set_."""
        def loss(module):
            with torch.no_grad():
                temp = torch.empty_like(module.weight).set_(module.weight)
            return (temp * module.weight).sum()

        model, window = self._view_window(loss)
        for variant in window.variants.values():
            nodes = list(variant.graph.nodes)
            binding, = [n for n in nodes if n.target is torch.ops.aten.set_.source_Tensor]
            reads = [n for n in binding.users if n.target is torch.ops.aten.mul.Tensor]
            self.assertEqual(len(reads), 2)
            self.assertFalse(any(n.meta.get("comm_type") == "fsdp_reshard_free" for n in nodes))
        self._check_view_updates(model, window, 2)

    def test_late_slice_precedes_release(self) -> None:
        """Creating a saved slice after the loss still requires live forward storage."""
        class Block(nn.Module):
            """Keep the saved slice in a forward module scope."""

            def forward(self) -> torch.Tensor:
                """Save a slice after computing the root loss."""
                return SavedWeightLoss.apply(self.weight, "late_slice")

        model, window = self._view_window(lambda module: module(), Block())
        for variant in window.variants.values():
            nodes = list(variant.graph.nodes)
            forward, backward = [n for n in nodes if n.target is torch.ops.aten.slice.Tensor]
            free, = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reshard_free"]
            self.assertIs(forward.args[0], free.args[0])
            self.assertTrue(forward < free < backward)
            self.assertEqual(backward.args[0].args[0].meta["comm_type"], "fsdp_all_gather_backward")
        self._check_view_updates(model, window)

    def test_lift_keeps_gather_alive_until_read(self) -> None:
        """Rebuild lift from the backward gather and release each storage after its read."""
        def loss(module):
            view = torch.ops.aten._unsafe_view.default(module.weight, [2])
            return torch.ops.aten.lift.default(view).square().sum() / 2

        model, window = self._view_window(loss)
        for variant in window.variants.values():
            nodes = list(variant.graph.nodes)
            lifts = [n for n in nodes if n.target is torch.ops.aten.lift.default]
            self.assertEqual(len(lifts), 2)
            for lift, suffix in zip(lifts, ("", "_backward")):
                view = lift.args[0]
                self.assertIs(view.target, torch.ops.aten._unsafe_view.default)
                wait = view.args[0]
                self.assertEqual(wait.target, torch.ops._c10d_functional.wait_tensor)
                self.assertEqual(wait.args[0].meta["comm_type"], f"fsdp_all_gather{suffix}")
                read, = [n for n in lift.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                free, = [n for n in nodes if n.meta.get("comm_type") == f"fsdp_reshard_free{suffix}"]
                self.assertIs(free.args[0], wait)
                self.assertTrue(wait < view < lift < read < free)
                if not suffix:
                    self.assertLess(free, lifts[1])
        self._check_view_updates(model, window)

    def _check_view_updates(self, model, window, loss_factor=1):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
        for expected_loss, grad, weight in ((1.0, 2.0, 0.75), (0.5625, 1.5, 0.5625)):
            for last in (False, True):
                window.last = last
                with torch.no_grad(), _LocalCollectives():
                    actual, = window.run(dict(model.named_parameters()), [model.weight])
                self.assertEqual(actual.item(), loss_factor * expected_loss)
                if not last:
                    self.assertIsNone(model.weight.grad)
            self.assertEqual(model.weight.grad.item(), grad)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.assertIsNone(model.weight.grad)
            self.assertEqual(model.weight.item(), weight)

    def test_unsafe_split_rematerializes_both_views(self) -> None:
        """Both split outputs must be read before their respective gather is freed."""
        for target, sizes in ((torch.ops.aten.unsafe_split.Tensor, 1),
                              (torch.ops.aten.unsafe_split_with_sizes.default, [1, 1])):
            with self.subTest(target=target):
                def loss(module, split=target, spec=sizes):
                    view = torch.ops.aten._unsafe_view.default(module.weight, [2])
                    left, right = split(view, spec)
                    return (left.square().sum() + right.square().sum()) / 2

                model, window = self._view_window(loss)
                for variant in window.variants.values():
                    nodes = list(variant.graph.nodes)
                    forward, backward = [n for n in nodes if n.target is target]
                    free, = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reshard_free"]
                    release, = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reshard_free_backward"]
                    wait = backward.args[0].args[0]
                    self.assertEqual(wait.target, torch.ops._c10d_functional.wait_tensor)
                    self.assertEqual(wait.args[0].meta["comm_type"], "fsdp_all_gather_backward")
                    self.assertLess(free, wait)
                    for split, end in ((forward, free), (backward, release)):
                        views = [n for n in split.users if n.target is operator.getitem]
                        self.assertCountEqual([n.args[1] for n in views], [0, 1])
                        for view in views:
                            read, = [n for n in view.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                            self.assertLess(read, end)
                for last in (False, True):
                    window.last = last
                    with torch.no_grad(), _LocalCollectives():
                        actual, = window.run(dict(model.named_parameters()), [model.weight])
                    self.assertEqual(actual.item(), 1.0)
                self.assertEqual(model.weight.grad.item(), 2.0)

    def test_returned_weight_views_survive_reshard(self) -> None:
        """A loss or metric can keep a gathered storage live past another reader."""
        for root in (True, False):
            with self.subTest(root=root):
                def loss(module, view_is_root=root):
                    view = module.weight[0]
                    other = torch.ones(2).add_(module.weight)[1]
                    return (view, {"aux": other}) if view_is_root else (other, {"aux": view})

                model, window = self._view_window(loss)
                for variant in window.variants.values():
                    nodes = list(variant.graph.nodes)
                    output_view = nodes[-1].args[0][0 if root else 1]
                    source = output_view.args[0]
                    frees = ("fsdp_reshard_free", "fsdp_reshard_free_backward")
                    self.assertNotIn(source, [n.args[0] for n in nodes if n.meta.get("comm_type") in frees])
                for last in (False, True):
                    window.last = last
                    with torch.no_grad(), _LocalCollectives():
                        actual, aux = window.run(dict(model.named_parameters()), [model.weight])
                    self.assertEqual((actual.item(), aux.item()), (1, 2) if root else (2, 1))
                self.assertEqual(model.weight.grad.item(), 2 if root else 0)

    def test_backward_output_alias_protects_only_its_storage(self) -> None:
        """A returned backward view must not disable unrelated backward frees."""
        graph = fx.Graph()
        saved = graph.placeholder("saved")
        other = graph.placeholder("other")
        view = graph.call_function(torch.ops.aten.select.int, (saved, 0, 0))
        detached = graph.call_function(torch.ops.aten.detach.default, (view,))
        read = graph.call_function(torch.ops.aten.add.Tensor, (saved, other))
        for node in (view, detached, read):
            node.meta["autograd_backward"] = True
        graph.output((read, detached))
        order = {node: index for index, node in enumerate(graph.nodes)}
        fsdp = FSDPPass()
        self.assertIsNone(fsdp._last_data_reader(saved, order, backward=True))
        self.assertIs(fsdp._last_data_reader(other, order, backward=True), read)

    def test_read_only_unsafe_view_inplace_operand(self) -> None:
        """Rebuild the weight without repeating a write to an independent tensor."""
        def loss(module):
            view = torch.ops.aten._unsafe_view.default(module.weight, [2])
            temp = torch.ones_like(module.weight).add_(view)
            return (temp.square().sum() + module.weight.square().sum()) / 2

        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(2))
        reference = nn.Module()
        reference.weight = nn.Parameter(torch.ones(2))
        joint = trace_model_graph(model, loss, {})
        module = joint.graph_module
        mark_full_gradients(module)
        with _patch_dist():
            FSDPPass().run(module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp",
                           gradient_reductions={"weight": GradientReduction("sum", 1)})
        window = GradientWindow(module, joint.param_names, set(), True, False, False)
        for variant in window.variants.values():
            writes = [n for n in variant.graph.nodes if n.target == torch.ops.aten.add_.Tensor]
            self.assertEqual(len(writes), 1)
            self.assertTrue(any(user.meta.get("autograd_backward") for user in writes[0].users))
            view = writes[0].args[1]
            self.assertIs(view.target, torch.ops.aten._unsafe_view.default)
            order = {node: index for index, node in enumerate(variant.graph.nodes)}
            self.assertIs(FSDPPass()._last_data_reader(view, order, backward=False), writes[0])
            free, = [n for n in order if n.meta.get("comm_type") == "fsdp_reshard_free"]
            self.assertLess(writes[0], free)
        for value in (1.0, 0.25, -0.125):
            model.weight.detach().fill_(value)
            reference.weight.detach().fill_(value)
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            for last in (False, True):
                expected = loss(reference)
                expected.backward()
                window.last = last
                with torch.no_grad(), _LocalCollectives():
                    actual, = window.run(dict(model.named_parameters()), [model.weight])
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                grad = model.weight.grad if last else window.full[0]
                torch.testing.assert_close(grad, reference.weight.grad[:grad.numel()], atol=0, rtol=0)

    def test_foreach_write_keeps_saved_weight(self) -> None:
        """A void Tensor[] write must survive resharding across both microbatches."""
        def loss(module):
            view = torch.ops.aten._unsafe_view.default(module.weight, [2])
            torch._foreach_add_([view], 1.0)
            return SavedWeightLoss.apply(module.weight, False)

        model = nn.Module()
        model.weight = nn.Parameter(torch.ones(2))
        joint = trace_model_graph(model, loss, {})
        module = joint.graph_module
        mark_full_gradients(module)
        with _patch_dist():
            FSDPPass().run(module, PassConfig(fsdp_degree=2, fsdp_reshard_after_forward=True),
                           model=model, fsdp_group_name="fsdp",
                           gradient_reductions={"weight": GradientReduction("sum", 1)})
        window = GradientWindow(module, joint.param_names, set(), True, False, False)
        for value in (1.0, 0.5, 0.125):
            model.weight.detach().fill_(value)
            model.zero_grad(set_to_none=True)
            for last in (False, True):
                reference = nn.Module()
                reference.weight = nn.Parameter(torch.full((2,), value))
                expected = loss(reference)
                expected.backward()
                window.last = last
                with torch.no_grad(), _LocalCollectives():
                    actual, = window.run(dict(model.named_parameters()), [model.weight])
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                grad = model.weight.grad if last else window.full[0]
                target = reference.weight.grad[:1] * 2 if last else reference.weight.grad
                torch.testing.assert_close(grad, target, atol=0, rtol=0)
            self.assertFalse(window.full)

    def test_parameter_write_keeps_original_storage(self) -> None:
        """A write through a sibling view must survive a direct backward read."""
        graph = fx.Graph()
        root = graph.placeholder("weight")
        view = graph.call_function(torch.ops.aten._unsafe_view.default, (root, [2]))
        write = graph.call_function(torch.ops.aten.add_.Tensor, (view,), {"other": root})
        read = graph.call_function(torch.ops.aten.clone.default, (root,))
        read.meta["autograd_backward"] = True
        graph.output(read)
        fsdp = FSDPPass()
        order = {node: index for index, node in enumerate(graph.nodes)}
        self.assertIs(fsdp._last_data_reader(root, order, backward=False), write)
        fsdp._reshard_param(graph, SimpleNamespace(wait_node=root, param_node=root))
        self.assertEqual(list(graph.nodes), list(order))

    def test_saved_weight_reduction_dependency(self) -> None:
        """Every variant must accumulate once and feed that value to the final RS."""
        def unsafe_view_loss(module):
            weight = torch.ops.aten._unsafe_view.default(module.odd, [3, 4])
            return SavedWeightLoss.apply(weight, False)

        losses = {
            "weight": lambda m: SavedWeightLoss.apply(m.odd, False),
            "view": lambda m: SavedWeightLoss.apply(m.odd, True),
            "unsafe_view": unsafe_view_loss,
        }
        for name, loss in losses.items():
            for retain in (False, True):
                with self.subTest(name=name, retain=retain):
                    model = _OddParam()
                    joint = trace_model_graph(model, loss, {})
                    module = joint.graph_module
                    mark_full_gradients(module)
                    config = PassConfig(fsdp_degree=2, fsdp_reshard_after_forward=not retain)
                    with _patch_dist():
                        FSDPPass().run(
                            module, config, model=model, fsdp_group_name="fsdp",
                            gradient_reductions={"odd": GradientReduction("sum", 2)},
                        )
                    window = GradientWindow(module, joint.param_names, set(), True, retain, False)
                    for (defer, reuse), variant in window.variants.items():
                        nodes = list(variant.graph.nodes)
                        accumulator, = [node for node in nodes if node.target == "accumulate_full"]
                        self.assertEqual(accumulator.args[1], 0)
                        reductions = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reduce_scatter"]
                        self.assertEqual(len(reductions), int(not defer))
                        if reductions:
                            data = reductions[0].args[0]
                            while data.op == "call_function":
                                data = data.args[0]
                            self.assertIs(data, accumulator)
                        source = accumulator.args[2]
                        while source.target not in ("load_gather", torch.ops._c10d_functional.wait_tensor):
                            source = source.args[0]
                        if reuse:
                            self.assertEqual(source.target, "load_gather")
                        else:
                            kind = "fsdp_all_gather" if retain else "fsdp_all_gather_backward"
                            self.assertEqual(source.args[0].meta["comm_type"], kind)

    def test_indexer_shard_statistics(self) -> None:
        """Empty parameters remain in the records but contribute no diagnostic maxima."""
        empty = torch.empty(0, 256)
        previous = {"empty": empty, "dense": torch.ones(1, 256)}
        current = {"empty": empty, "dense": torch.full((1, 256), -2.0)}
        self.assertEqual(shard_abs_max(current), 2.0)
        self.assertEqual(shard_abs_max(current, previous), 3.0)
        self.assertIsNone(shard_abs_max({"empty": empty}))
        self.assertIsNone(shard_abs_max({"empty": empty}, previous))
        self.assertIsNone(shard_abs_max({}))
        self.assertEqual(current["empty"].shape, (0, 256))

    def test_indexer_logical_shards(self) -> None:
        """Compare TP-local rows across DP4 and reject corrupted data or padding."""
        ranks = (1, 3, 5, 7)
        source = torch.arange(512).reshape(2, 256).float()
        for rank in range(4):
            with self.subTest(rank=rank):
                shard = GraphInitShard((2, 256), (256, 1), 4, rank, ranks, None)
                eager = logical_shard(source[rank:rank + 1], None)
                self.assertEqual(eager.shape, (int(rank < 2), 256))
                physical = torch.zeros(1, 256)
                physical[:len(eager)].copy_(eager)
                actual = logical_shard(physical, shard)
                torch.testing.assert_close(actual, eager, atol=0, rtol=0)
                physical[0, 0] += 1
                if rank < 2:
                    with self.assertRaises(AssertionError):
                        torch.testing.assert_close(logical_shard(physical, shard), eager, atol=0, rtol=0)
                else:
                    with self.assertRaisesRegex(AssertionError, "padding"):
                        logical_shard(physical, shard)

    def test_replay_communication_checks_each_launch_and_wait(self) -> None:
        """Reject extra, omitted or unwaited collectives even when both groups are active."""
        model = nn.Linear(4, 4)
        graph = _linear_joint_graph()
        plan = FsdpPlan({"bias": FsdpParamSpec("fsdp_expert", 2)})
        with _patch_dist():
            FSDPPass().run(graph, PassConfig(fsdp_degree=2, fsdp_reshard_after_forward=False),
                           model=model, fsdp_plan=plan, fsdp_group_name="fsdp")
        joint = SimpleNamespace(graph_module=graph, param_names=graph.state_fqns, unused_params=set())
        compiler = SimpleNamespace(model=model, joint_graph=joint, _parameter_groups={"bias": ("fsdp_expert", 2)})
        groups = {"fsdp": [0, 1], "fsdp_expert": [0, 2]}
        with patch("tests.torch.compile._fsdp_replay._resolve_process_group", side_effect=groups.get), \
                patch("torch.distributed.get_process_group_ranks", side_effect=lambda group: group):
            expected = expected_events(compiler, True, True)
            with _LocalCollectives(), ReplayCommunication() as trace:
                graph(model.weight, model.bias, torch.ones(4), torch.ones(4, 4), torch.ones(4))
        launches = trace.verify(expected)
        self.assertEqual(len(launches), 4)
        compare_windows([launches + launches], [launches], 2)
        with self.assertRaises(AssertionError):
            compare_windows([launches + launches], [launches + launches], 2)
        for corrupted in (expected[:-2], expected + expected[-2:], expected[:-1]):
            trace.events = corrupted
            with self.assertRaises(AssertionError):
                trace.verify(expected)

    def test_run_shards_params_and_inserts_all_gather_and_reduce_scatter(self):
        """Test the happy path: shards params + inserts collectives."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)

        with _patch_dist(world_size=2, rank=0, initialized=True):
            result = pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertIs(result, gm, "run() should return the same graph_module")
        # Live model sharded in place (dim 0, rank 0 of a 2-way shard).
        self.assertEqual(
            tuple(model.weight.shape),
            (2, 4),
            (
                f"weight [4,4] should shard to (2,4) with fsdp_degree=2, "
                f"got {tuple(model.weight.shape)}"
            ),
        )
        self.assertEqual(
            tuple(model.bias.shape),
            (2,),
            (
                f"bias [4] should shard to (2,) with fsdp_degree=2, "
                f"got {tuple(model.bias.shape)}"
            ),
        )
        # AllGather (Shard->Replicate) on each sharded param placeholder.
        self.assertEqual(
            _count_targets(gm, "all_gather_into_tensor"),
            2,
            (
                f"expected 2 AllGather nodes (weight, bias), "
                f"got {_count_targets(gm, 'all_gather_into_tensor')}"
            ),
        )
        # ReduceScatter (Replicate->Shard) on each sharded param's grad.
        self.assertEqual(
            _count_targets(gm, "reduce_scatter_tensor"),
            2,
            (
                f"expected 2 ReduceScatter nodes (grad_weight, grad_bias), "
                f"got {_count_targets(gm, 'reduce_scatter_tensor')}"
            ),
        )
        # One wait after each AllGather and one after each ReduceScatter.
        self.assertEqual(
            _count_targets(gm, "wait_tensor"),
            4,
            (
                f"expected 4 wait_tensor nodes (2 ag + 2 rs), "
                f"got {_count_targets(gm, 'wait_tensor')}"
            ),
        )
        # Gradient reduction averages over the FSDP axis, matching eager
        # ``fully_shard`` (never sums).
        self.assertEqual(
            set(_reduce_ops(gm, "reduce_scatter_tensor")),
            {"avg"},
            "FSDP grads must reduce_scatter with 'avg', not 'sum'",
        )

    def test_mixed_precision_cast_precedes_gather_without_reshard(self):
        """The compute dtype cast must precede the unsunk AllGather."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2, fsdp_reshard_after_forward=False)
        gm = _linear_joint_graph()
        weight = next(iter(gm.graph.nodes))
        weight.meta["fsdp_compute_dtype"] = torch.bfloat16
        model = nn.Linear(4, 4)

        with _patch_dist(world_size=2, rank=0, initialized=True):
            FSDPPass().run(gm, cfg, model=model, fsdp_group_name="fsdp")

        gm.graph.lint()
        gather = next(node for node in gm.graph.nodes
                      if node.meta.get("comm_type") == "fsdp_all_gather" and node.meta.get("param_name") == "weight")
        shard_cast = gather.args[0]
        self.assertEqual(shard_cast.target, torch.ops.prims.convert_element_type.default)
        self.assertEqual(shard_cast.args, (weight, torch.bfloat16))

    def test_mixed_precision_backward_gather_marks_only_new_cast(self):
        """Keep the shared parameter placeholder out of the backward phase."""
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        precision = GraphMixedPrecision(model, MixedPrecisionPolicy(param_dtype=torch.bfloat16), (model,))
        joint = trace_model_graph(
            model, lambda model, x: model(x).float().square().mean(),
            {"x": torch.ones(2, 4)}, mixed_precision=precision,
        )
        gm = joint.graph_module
        with _patch_dist():
            FSDPPass().run(gm, PassConfig(fsdp_enabled=True, fsdp_degree=2), model=model, fsdp_group_name="fsdp")

        gather = next(node for node in gm.graph.nodes if node.meta.get("comm_type") == "fsdp_all_gather_backward")
        cast = gather.args[0]
        self.assertIs(cast.meta.get("autograd_backward"), True)
        self.assertNotIn("autograd_backward", cast.args[0].meta)
        wait = next(iter(gather.users))
        self.assertIs(wait.meta["val"], gather.meta["val"])
        self.assertEqual(wait.meta["val"].dtype, torch.bfloat16)
        self.assertEqual(tuple(wait.meta["val"].shape), (4, 4))
        self.assertEqual(wait.meta["val"].device, cast.meta["val"].device)
        gm.graph.lint()

    def test_mixed_precision_gather_skips_only_eliminated_cast_anchor(self):
        """Sink AllGather past unrelated computation only when the cast is removed."""
        config = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        cast_op = getattr(torch.ops.aten, "_to_copy").default
        for options in ({}, {"non_blocking": True}):
            with self.subTest(options=options):
                gm = _linear_joint_graph()
                weight, _, inputs, matmul, *_ = gm.graph.nodes
                weight.meta["fsdp_compute_dtype"] = torch.bfloat16
                with gm.graph.inserting_before(matmul):
                    cast = gm.graph.call_function(cast_op, (weight,), {"dtype": torch.bfloat16, **options})
                    activation = gm.graph.call_function(torch.neg, (inputs,))
                matmul.args = (cast, activation)
                model = nn.Linear(4, 4)

                with _patch_dist():
                    FSDPPass().run(gm, config, model=model, fsdp_group_name="fsdp")

                order = {node: index for index, node in enumerate(gm.graph.nodes)}
                gather = next(node for node in order if node.meta.get("comm_type") == "fsdp_all_gather"
                              and node.meta.get("param_name") == "weight")
                if options:
                    self.assertLess(order[gather], order[cast])
                else:
                    self.assertNotIn(cast, order)
                    self.assertLess(order[activation], order[gather])
                self.assertLess(order[gather], order[matmul])
                gm.graph.lint()

    def test_run_skips_frozen_params(self):
        """Test frozen params are not all-gathered or sharded.

        The tracer omits frozen params from the gradient list and
        ``_shard_live_model_params`` leaves them full-size, so
        ``_identify_params_in_fsdp_modules`` must skip them too. Otherwise the
        graph would all_gather a full tensor (treating it as a shard) while the
        live model still holds the full shape.
        """
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _frozen_joint_graph()
        model = _FrozenParam()
        before_frozen = tuple(model.frozen.shape)

        with _patch_dist(world_size=2, rank=0, initialized=True):
            result = pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertIs(result, gm, "run() should return the same graph_module")
        # Trainable param sharded, frozen param left full-size in the model.
        self.assertEqual(tuple(model.trainable.shape), (2, 4))
        self.assertEqual(
            tuple(model.frozen.shape),
            before_frozen,
            (
                f"frozen param must stay full-size, "
                f"got {tuple(model.frozen.shape)} expected {before_frozen}"
            ),
        )
        # Only the trainable param is gathered / reduced.
        self.assertEqual(
            _count_targets(gm, "all_gather_into_tensor"),
            1,
            (
                f"only the trainable param should all_gather, "
                f"got {_count_targets(gm, 'all_gather_into_tensor')}"
            ),
        )
        self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 1)

    def test_run_pad_shards_non_divisible_params(self):
        """Test params whose dim 0 is not divisible by ``fsdp_degree`` are pad-sharded.

        Mirrors eager ``fully_shard``: dim 0 is zero-padded to a multiple of the
        degree so the parameter is still sharded (uniform shard size) and
        gradient-reduced, instead of being left replicated. The graph gathers the
        padded shard, narrows the gathered tensor back to the real size, and pads
        the gradient back to the padded size before the reduce_scatter.
        """
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _odd_joint_graph()
        model = _OddParam()
        self.assertEqual(tuple(model.odd.shape), (3, 4))
        next(iter(gm.graph.nodes)).meta["val"] = FakeTensorMode().from_tensor(model.odd)

        with _patch_dist(world_size=2, rank=0, initialized=True):
            result = pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertIs(result, gm, "run() should return the same graph_module")
        # 3 rows, degree 2 -> padded to 4 -> this rank owns a uniform 2-row shard.
        gather = next(node for node in gm.graph.nodes if node.meta.get("comm_type") == "fsdp_all_gather")
        wait = next(iter(gather.users))
        narrow = next(node for node in wait.users if node.target == torch.ops.aten.narrow.default)
        self.assertEqual(tuple(wait.meta["val"].shape), (4, 4))
        self.assertEqual(tuple(narrow.meta["val"].shape), (3, 4))
        self.assertEqual(
            tuple(model.odd.shape),
            (2, 4),
            (
                "non-divisible param must be pad-sharded to a uniform shard, "
                f"got shape={tuple(model.odd.shape)}"
            ),
        )
        self.assertEqual(
            _count_targets(gm, "all_gather_into_tensor"),
            1,
            "pad-sharded param must get one AllGather of the padded shard",
        )
        self.assertEqual(
            _count_targets(gm, "reduce_scatter_tensor"),
            1,
            "pad-sharded param must get one ReduceScatter",
        )
        narrows = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and "narrow" in str(n.target)
        ]
        self.assertEqual(
            len(narrows), 1, "the padded full tensor must be narrowed back once"
        )
        self.assertEqual(
            tuple(narrows[0].args[1:]),
            (0, 0, 3),
            "the narrow must restore the real dim 0 (3 rows)",
        )
        self.assertEqual(
            _count_targets(gm, "constant_pad_nd"),
            1,
            "the [3, 4] gradient must be padded back to [4, 4] before reduction",
        )

    def test_source_replicate_sum_follows_waited_fsdp_reduction(self):
        """Source gradients sum after shard reduction and before replica reduction."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        policies = dict.fromkeys({"weight", "bias"}, GradientReduction("sum", 8))
        with _patch_dist(world_size=8):
            FSDPPass().run(
                gm, PassConfig(dp_mode="hsdp", fsdp_degree=4, dp_replicate_degree=2),
                model=model, fsdp_group_name="fsdp",
                gradient_reductions=policies, source_gradient_groups={"bias": "tp"},
            )
        gm.graph.lint()
        self.assertEqual(gm.fsdp_sharded_param_names, {"weight", "bias"})
        reductions = [node for node in gm.graph.nodes if node.meta.get("comm_type") == "fsdp_reduce_scatter"]
        self.assertEqual({node.meta["param_name"] for node in reductions}, {"weight", "bias"})
        self.assertTrue(all(node.args[1:] == ("sum", 4, "fsdp") for node in reductions))
        source = [node for node in gm.graph.nodes if node.meta.get("comm_type") == "source_all_reduce"]
        self.assertEqual(len(source), 1)
        self.assertEqual(source[0].meta["param_name"], "bias")
        self.assertEqual(source[0].args[1:], ("sum", "tp"))
        wait = source[0].args[0].args[0]
        self.assertIn("wait_tensor", str(wait.target))
        self.assertEqual(wait.args[0].meta["comm_type"], "fsdp_reduce_scatter")
        replica = next(node for node in gm.graph.nodes if node.meta.get("comm_type") == "dp_all_reduce"
                       and node.meta["param_name"] == "bias")
        self.assertEqual(replica.args[0].args, (source[0],))
        bridge = source[0].args[0]
        self.assertEqual(bridge.target, torch.ops.aten.contiguous.default)
        self.assertTrue(
            bridge.meta.get("fsdp_grad_reduction_prepare"),
            "the source bridge must let PpPass reach the primary reduce_scatter",
        )

    def test_unit_binding_overrides_default_group(self) -> None:
        """Bound parameters use their unit group; others retain the dense group."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        with _patch_dist(world_size=8):
            FSDPPass().run(gm, PassConfig(fsdp_degree=4), model=model,
                           fsdp_plan=FsdpPlan({"weight": FsdpParamSpec("unit", 2)}))
        gm.graph.lint()
        self.assertEqual(tuple(model.weight.shape), (2, 4))
        self.assertEqual(tuple(model.bias.shape), (1,))
        self.assertEqual(gm.fsdp_sharded_param_names, {"weight", "bias"})
        expected = {"weight": (2, "unit"), "bias": (4, "fsdp")}
        for comm_type, first_arg in (("fsdp_all_gather", 1), ("fsdp_reduce_scatter", 2)):
            actual = {node.meta["param_name"]: node.args[first_arg:] for node in gm.graph.nodes
                      if node.meta.get("comm_type") == comm_type}
            self.assertEqual(actual, expected)

    def test_rejects_preinitialized_shard_excluded_by_policy(self):
        """An excluded pre-sharded weight must fail before graph or live sharding."""
        cases = (
            {"fsdp_plan": FsdpPlan({"weight": FsdpParamSpec("fsdp", 2, pad_policy="replicate")})},
            {"fsdp_plan": FsdpPlan({"weight": FsdpParamSpec("fsdp", 2, mode="skip")})},
        )
        for options in cases:
            with self.subTest(options=options), _patch_dist(world_size=2):
                model = nn.Linear(4, 2)
                model._graph_init_shards = {"weight": GraphInitShard((4, 4), (4, 1), 2, 0, (0, 1), None)}
                gm = _linear_joint_graph()
                gm.graph.find_nodes(op="placeholder")[0].meta["val"] = torch.empty(4, 4, device="meta")

                with self.assertRaisesRegex(ValueError, "does not shard pre-initialized parameters.*weight"):
                    FSDPPass().run(gm, PassConfig(fsdp_degree=2), model=model, **options)
                self.assertEqual(tuple(model.bias.shape), (2,))
                self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 0)

    def test_deferred_replica_all_reduce_preserves_source_sum(self):
        """Output shard gradients and record the exact deferred replica collectives."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        with _patch_dist(world_size=8):
            FSDPPass().run(
                gm, PassConfig(dp_mode="hsdp", fsdp_degree=4, dp_replicate_degree=2), model=model,
                source_gradient_groups={"bias": "tp"}, defer_replica_all_reduce=True,
            )
        self.assertEqual(gm.meta["deferred_replica_gradients"], {
            0: ("dp_replicate", "avg"),
            1: ("dp_replicate", "avg"),
        })
        comm_types = [node.meta.get("comm_type") for node in gm.graph.nodes]
        self.assertEqual(comm_types.count("fsdp_reduce_scatter"), 2)
        self.assertEqual(comm_types.count("source_all_reduce"), 1)
        self.assertNotIn("dp_all_reduce", comm_types)

    def test_four_shard_fusion_matches_eager_gradient_layout(self) -> None:
        """Pack BF16 gradients in unit order before a TP sum, including the last shard's padding."""
        gm = _linear_joint_graph()
        weight = torch.arange(28, dtype=torch.bfloat16).reshape(7, 4)
        bias = torch.arange(7, dtype=torch.bfloat16) + 32
        for node, grad in zip(gm.graph.find_nodes(op="placeholder")[-2:], (weight, bias)):
            node.meta["val"] = grad
        with _patch_dist(world_size=8):
            FSDPPass().run(
                gm, PassConfig(dp_mode="hsdp", fsdp_degree=4, dp_replicate_degree=2),
                model=nn.Linear(4, 7), defer_replica_all_reduce=True, comm_fusion=True,
                gradient_reductions=dict.fromkeys(("weight", "bias"), GradientReduction("sum", 8)),
                source_gradient_groups={"weight": "tp"},
            )
        ranks = {"fsdp": (0, 1, 2, 3)}
        separate = plan_unit_reduce_scatters(gm, ranks, {"bias": (0, 0), "weight": (1, 0)})
        self.assertEqual(len(separate.buckets), 2)
        plan = plan_unit_reduce_scatters(gm, ranks, {"bias": (0, 0), "weight": (0, 1)})
        apply_rs_buckets(gm, plan)
        gm.graph.lint()
        launch, = (node for node in gm.graph.nodes if node.meta.get("comm_type") == "fsdp_reduce_scatter")
        self.assertEqual(launch.meta["fsdp_bucket_members"], ("bias", "weight"))
        # Evaluate the actual FX pack with only the transport and forward graph removed.
        output = next(node for node in gm.graph.nodes if node.op == "output")
        output.args = (launch.args[0],)
        gm.graph.eliminate_dead_code(is_impure_node=lambda node: node.op in ("placeholder", "output"))
        gm.recompile()
        packed = gm(None, None, None, weight, bias)
        expected = torch.empty(4, 10, dtype=torch.bfloat16)
        torch._chunk_cat([bias / 8, weight / 8], dim=0, num_chunks=4, out=expected)
        torch.testing.assert_close(packed.view_as(expected), expected, rtol=0, atol=0)

    def test_fusion_defers_single_replica_expert_writeback(self):
        """Delay writeback for both sharded and local expert buckets in fusion mode."""
        cfg = PassConfig(dp_mode="hsdp", fsdp_degree=4, dp_replicate_degree=2)
        for degree, fusion in ((4, False), (4, True), (1, True)):
            with self.subTest(degree=degree, fusion=fusion), _patch_dist(world_size=8):
                gm = _linear_joint_graph()
                expert = FsdpParamSpec("fsdp_expert", degree, mode="shard" if degree > 1 else "replicate")
                FSDPPass().run(
                    gm, cfg, model=nn.Linear(4, 4), fsdp_plan=FsdpPlan({"weight": expert}),
                    defer_replica_all_reduce=True, comm_fusion=fusion,
                )
                expected = {1: ("dp_replicate", "avg")}
                if fusion:
                    expected[0] = (None, "avg")
                self.assertEqual(gm.meta["deferred_replica_gradients"], expected)

    def test_ddp_metadata_does_not_claim_physical_shards(self):
        """Clipping must see replication when the pass only reduces DDP gradients."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        with _patch_dist(world_size=4):
            FSDPPass().run(gm, PassConfig(dp_mode="ddp", dp_replicate_degree=4), model=model)
        self.assertFalse(gm.fsdp_sharded_param_names)
        self.assertEqual(tuple(model.weight.shape), (4, 4))

    def test_run_rejects_non_divisible_expert_param(self):
        """Do not silently replicate an unsynchronized trainable expert."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=4)
        for shape in ((2, 4), ()):
            with self.subTest(shape=shape):
                gm = _odd_joint_graph()
                model = _OddParam()
                model.odd = nn.Parameter(torch.zeros(shape))
                with _patch_dist(world_size=4, rank=0, initialized=True):
                    with self.assertRaisesRegex(ValueError, "degree 4"):
                        FSDPPass().run(
                            gm, cfg, model=model, fsdp_group_name="fsdp",
                            fsdp_plan=FsdpPlan({"odd": FsdpParamSpec("fsdp_expert", 4, pad_policy="error")}),
                            gradient_reductions={"odd": GradientReduction("sum", 4)},
                        )
                self.assertEqual(tuple(model.odd.shape), shape)
                self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 0)

    def test_expert_selection_skips_buffers_and_frozen_params(self):
        """Keep mixed state intact, including traces without parameter flags."""
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                model = _FrozenParam()
                model.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
                model.register_buffer("buf", torch.ones(3))
                gm = _frozen_joint_graph()
                with gm.graph.inserting_before(next(node for node in gm.graph.nodes if node.name == "x")):
                    gm.graph.placeholder("buf")
                gm.state_fqns.append("buf")
                gm.state_is_param.append(False)
                gm.num_state_inputs += 1
                if legacy:
                    del gm.state_is_param
                with _patch_dist(world_size=2):
                    FSDPPass().run(
                        gm, PassConfig(fsdp_degree=2), model=model,
                        fsdp_plan=FsdpPlan({
                            "frozen": FsdpParamSpec("fsdp_expert", 2, mode="skip"),
                            "buf": FsdpParamSpec("fsdp_expert", 2, mode="skip"),
                        }),
                        gradient_reductions=dict.fromkeys({"frozen", "buf"}, GradientReduction("sum", 2)),
                    )
                self.assertEqual(tuple(model.trainable.shape), (2, 4))
                torch.testing.assert_close(model.frozen, torch.ones(3), atol=0, rtol=0)
                torch.testing.assert_close(model.buf, torch.ones(3), atol=0, rtol=0)
                self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 1)
                self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 1)

    def test_plan_uses_default_gradient_reduction(self):
        """A plan without an explicit policy falls back to the pass default."""
        with _patch_dist(world_size=4):
            gm = _odd_joint_graph()
            FSDPPass().run(
                gm, PassConfig(fsdp_degree=4), model=_OddParam(),
                fsdp_plan=FsdpPlan({"odd": FsdpParamSpec("fsdp_expert", 2)}),
            )
        reductions = [node for node in gm.graph.nodes if node.meta.get("comm_type") == "fsdp_reduce_scatter"]
        self.assertEqual([node.args[1:] for node in reductions], [("avg", 2, "fsdp_expert")])

    def _assert_gradient_reductions(self, graph_module, reductions):
        """Dense AVG and expert prescaled SUM use their selected groups."""
        scales = [node for node in graph_module.graph.nodes if node.target == torch.ops.aten.mul.Tensor]
        self.assertEqual([node.args[1] for node in scales], [0.25])
        self.assertEqual(scales[0].args[0].name, "grad_lin_weight")
        self.assertTrue(
            scales[0].meta.get("fsdp_grad_reduction_prepare"),
            "PpPass needs the prep tag to pin the replicated-branch scale node",
        )
        for node in reductions:
            self.assertEqual(node.args[1], "sum" if node.args[-1] == "edp" else "avg")
            if node.args[-1] == "edp":
                self.assertIs(node.args[0].args[0], scales[0])

    def _assert_expert_group_wiring(self, gm, degree: int) -> None:
        """Check the dense/expert collective groups produced for ``degree``."""
        expected_gathers = {"lin.bias": (4, "dense")}
        if degree > 1:
            expected_gathers["lin.weight"] = (degree, "edp")
        gathers = {
            node.meta["param_name"]: node.args[1:]
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "fsdp_all_gather"
        }
        self.assertEqual(gathers, expected_gathers)
        self.assertEqual(_count_targets(gm, "constant_pad_nd"), 1)
        self.assertEqual(_count_targets(gm, "narrow"), 1)
        reductions = [
            node for node in gm.graph.nodes
            if node.meta.get("comm_type") == "fsdp_reduce_scatter"
        ]
        self.assertEqual(
            {node.args[2:] for node in reductions}, set(expected_gathers.values())
        )
        self.assertTrue(all(
            node.args[0].target == torch.ops.aten.contiguous.default
            for node in reductions
        ))
        replicated = [
            node for node in gm.graph.nodes
            if node.meta.get("comm_type") == "fsdp_all_reduce"
        ]
        self.assertEqual([node.args[2] for node in replicated], ["dense"])
        groups = {
            node.meta["comm_group"]
            for node in gm.graph.nodes
            if "comm_group" in node.meta
        }
        self.assertEqual(groups, {"dense", "edp"} if degree > 1 else {"dense"})
        self._assert_gradient_reductions(gm, reductions)

    def test_expert_group_with_dense_padding_and_scalar_reduction(self):
        """Keep dense padding/scalar sync while experts shard or stay local."""
        for degree in (1, 2):
            with self.subTest(edp_degree=degree):
                model = _WrappedPlusRootParam()
                model.lin.weight.data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
                model.lin.bias = nn.Parameter(torch.arange(3, dtype=torch.float32))
                model.extra = nn.Parameter(torch.tensor(2.0))
                weight = torch.detach(model.lin.weight).clone()
                gm = _lin_bias_extra_joint_graph()
                with _patch_dist(world_size=4) as mocked, patch(_RESOLVE_PG_PATH, side_effect=lambda name: name):
                    mocked.get_world_size.side_effect = (
                        lambda group=None, edp_degree=degree: edp_degree if group == "edp" else 4
                    )
                    mocked.get_rank.side_effect = (
                        lambda group=None, edp_degree=degree: edp_degree - 1 if group == "edp" else 3
                    )
                    FSDPPass().run(
                        gm, PassConfig(fsdp_degree=4), model=model, fsdp_group_name="dense",
                        fsdp_plan=FsdpPlan({
                            "lin.weight": FsdpParamSpec(
                                "edp", degree, mode="replicate" if degree == 1 else "shard",
                                pad_policy="error",
                            ),
                        }),
                        gradient_reductions={"lin.weight": GradientReduction("sum", 4)},
                    )
                expected_weight = weight[2:] if degree > 1 else weight
                torch.testing.assert_close(model.lin.weight, expected_weight, atol=0, rtol=0)
                torch.testing.assert_close(model.lin.bias, torch.zeros(1), atol=0, rtol=0)
                self.assertEqual(model.extra.ndim, 0)
                self._assert_expert_group_wiring(gm, degree)

    def test_expert_only_edp1_normalizes_without_collectives(self):
        """A singleton expert group still normalizes by the explicit DP domain."""
        for dp_degree in (3, 8):
            with self.subTest(dp_degree=dp_degree):
                model = _OddParam()
                gm = _odd_joint_graph()
                output = next(node for node in gm.graph.nodes if node.op == "output")
                output.args = ([*output.args[0], output.args[0][0]],)
                gm.loss_dict_keys = ["aux"]
                with _patch_dist(world_size=dp_degree) as mocked:
                    mocked.get_world_size.side_effect = (
                        lambda group=None, degree=dp_degree: degree if group is None else 1
                    )
                    FSDPPass().run(
                        gm, PassConfig(fsdp_degree=dp_degree), model=model,
                        fsdp_plan=FsdpPlan({
                            "odd": FsdpParamSpec("fsdp_expert", 1, mode="replicate", pad_policy="error"),
                        }),
                        gradient_reductions={"odd": GradientReduction("sum", dp_degree)},
                    )
                loss, gradient, aux = gm(model.odd, torch.ones(4, 1), torch.full_like(model.odd, dp_degree))
                torch.testing.assert_close(gradient, torch.ones_like(model.odd), rtol=0, atol=0)
                torch.testing.assert_close(loss, aux, rtol=0, atol=0)
                self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 0)
                self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 0)
                self.assertEqual(_count_targets(gm, "wait_tensor"), 0)

    def test_expert_edp_replication_chains_reduce_then_replicate(self):
        """EDP replicate shards on edp_shard, then all-reduces on its own axis."""
        gm = _odd_joint_graph()
        model = _OddParam()
        model.odd = nn.Parameter(torch.zeros(4, 4))
        with _patch_dist(world_size=4):
            FSDPPass().run(
                gm,
                PassConfig(fsdp_degree=4),
                model=model,
                fsdp_group_name="dense",
                fsdp_plan=FsdpPlan(
                    {
                        "odd": FsdpParamSpec(
                            "fsdp_expert",
                            2,
                            pad_policy="error",
                            replicate_group_name="fsdp_expert_replicate",
                            replicate_degree=2,
                        ),
                    }
                ),
            )
        self.assertEqual(tuple(model.odd.shape), (2, 4))
        self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 1)
        reductions = [
            node
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "fsdp_reduce_scatter"
        ]
        self.assertEqual([node.args[2:] for node in reductions], [(2, "fsdp_expert")])
        replicated = [
            node
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "dp_all_reduce"
        ]
        self.assertEqual(
            [node.args[2:] for node in replicated], [("fsdp_expert_replicate",)]
        )
        self.assertEqual(_waited_rs_ar_chain(gm), 1)
        self.assertEqual(_count_targets(gm, "wait_tensor"), 3)

    def test_expert_pad_shard_chains_pad_reduce_replicate(self):
        """A non-divisible expert pads like eager fully_shard, then EDP reduces."""
        gm = _odd_joint_graph()
        model = _OddParam()
        with _patch_dist(world_size=4):
            FSDPPass().run(
                gm,
                PassConfig(fsdp_degree=4),
                model=model,
                fsdp_group_name="dense",
                fsdp_plan=FsdpPlan(
                    {
                        "odd": FsdpParamSpec(
                            "fsdp_expert",
                            2,
                            pad_policy="pad",
                            replicate_group_name="fsdp_expert_replicate",
                            replicate_degree=2,
                        ),
                    }
                ),
            )
        self.assertEqual(tuple(model.odd.shape), (2, 4))
        self.assertEqual(_count_targets(gm, "constant_pad_nd"), 1)
        reductions = [
            node
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "fsdp_reduce_scatter"
        ]
        self.assertEqual([node.args[2:] for node in reductions], [(2, "fsdp_expert")])
        replicated = [
            node
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "dp_all_reduce"
        ]
        self.assertEqual(
            [node.args[2:] for node in replicated], [("fsdp_expert_replicate",)]
        )
        self.assertEqual(_waited_rs_ar_chain(gm), 1)

    def test_expert_edp_replication_without_sharding_all_reduces_only(self):
        """A singleton expert shard keeps the parameter full and reduces EDP only."""
        gm = _odd_joint_graph()
        model = _OddParam()
        with _patch_dist(world_size=4):
            FSDPPass().run(
                gm,
                PassConfig(fsdp_degree=4),
                model=model,
                fsdp_group_name="dense",
                fsdp_plan=FsdpPlan(
                    {
                        "odd": FsdpParamSpec(
                            "fsdp_expert",
                            1,
                            mode="replicate",
                            pad_policy="error",
                            replicate_group_name="fsdp_expert_replicate",
                            replicate_degree=4,
                        ),
                    }
                ),
            )
        self.assertEqual(tuple(model.odd.shape), (3, 4))
        self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 0)
        self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 0)
        replicated = [
            node
            for node in gm.graph.nodes
            if node.meta.get("comm_type") == "dp_all_reduce"
        ]
        self.assertEqual(
            [node.args[2:] for node in replicated], [("fsdp_expert_replicate",)]
        )
        self.assertEqual(_count_targets(gm, "wait_tensor"), 1)

    def test_expert_pad_shards_and_skips_dense_group_under_ddp(self):
        """Dense ddp still pad-shards experts and never resolves the dense group."""
        gm = _odd_joint_graph()
        model = _OddParam()
        resolved = []

        def _record_resolve(name):
            resolved.append(name)
            return MagicMock()

        with _patch_dist(world_size=4) as mocked:
            mocked.get_rank.side_effect = lambda group=None: 0
            with patch(_RESOLVE_PG_PATH, side_effect=_record_resolve):
                FSDPPass().run(
                    gm,
                    PassConfig(dp_mode="ddp", dp_replicate_degree=4),
                    model=model,
                    fsdp_plan=FsdpPlan(
                        {
                            "odd": FsdpParamSpec(
                                "fsdp_expert",
                                2,
                                pad_policy="pad",
                                replicate_group_name="fsdp_expert_replicate",
                                replicate_degree=2,
                            ),
                        }
                    ),
                )
        self.assertEqual(tuple(model.odd.shape), (2, 4))
        self.assertEqual(_count_targets(gm, "constant_pad_nd"), 1)
        self.assertIn("fsdp_expert", resolved)
        self.assertNotIn("fsdp", resolved)

    def test_padded_noncontiguous_gradient_reduction_preserves_values_and_dtype(self) -> None:
        """Prescaling, padding and source-layout reduction keep their numerical contract."""
        collective_inputs = []

        class SimulatedReduction(fx.Interpreter):
            """Use identical peer gradients without creating process groups."""

            def call_function(self, target: object, args: tuple, kwargs: dict) -> object:
                """Execute preparation normally and simulate the collective results."""
                if "reduce_scatter_tensor" in str(target):
                    collective_inputs.append(args[0])
                    return args[0].chunk(args[2], dim=0)[-1] * args[2]
                if "all_reduce" in str(target):
                    collective_inputs.append(args[0])
                    return args[0] * 2
                if "wait_tensor" in str(target):
                    return args[0]
                return super().call_function(target, args, kwargs)

        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                collective_inputs.clear()
                gradient = torch.arange(1, 13, dtype=dtype).reshape(4, 3).t()
                original = gradient.clone()
                graph = fx.Graph()
                grad_node = graph.placeholder("gradient")
                grad_node.meta["val"] = gradient
                reduced = FSDPPass()._build_grad_reduction_nodes(
                    graph, grad_node, _GradReductionInfo("fsdp", 2, GradientReduction("sum", 8)),
                    pad_info=_PaddedParam(3, 4, 1, 2),
                )
                reduced = FSDPPass._insert_source_gradient_reduction(graph, reduced, "source")
                graph.output(reduced)
                result = SimulatedReduction(fx.GraphModule({}, graph)).run(gradient)
                expected = torch.cat((gradient / 2, gradient.new_zeros(1, 4)), dim=0)[2:]
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                torch.testing.assert_close(gradient, original, rtol=0, atol=0)
                self.assertEqual(result.dtype, dtype, f"expected dtype={dtype}, got dtype={result.dtype}")
                shapes = [tuple(value.shape) for value in collective_inputs]
                self.assertEqual(shapes, [(4, 4), (2, 4)], f"expected shapes={[(4, 4), (2, 4)]}, got shapes={shapes}")
                self.assertTrue(
                    all(value.is_contiguous() for value in collective_inputs),
                    f"expected contiguous inputs, got strides={[value.stride() for value in collective_inputs]}",
                )

    def test_run_uses_fsdp_degree_from_config_not_world_size(self):
        """Test ``fsdp_degree`` from the config wins over ``world_size``.

        Essential for a TP+FSDP hybrid, where the FSDP group is a proper
        sub-group of the world: sharding by ``world_size`` would over-shard
        along the TP axis. Here ``world_size=4`` but ``fsdp_degree=2`` -> the
        param is split in 2, not 4.
        """
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)

        with _patch_dist(world_size=4, rank=0, initialized=True):
            pas.run(gm, cfg, model=model, fsdp_group_name="fsdp")

        self.assertEqual(
            tuple(model.weight.shape),
            (2, 4),
            (
                f"config fsdp_degree=2 must win over world_size=4 -> (2,4), "
                f"got {tuple(model.weight.shape)} (world_size path would be (1,4))"
            ),
        )

class TestFSDPPassDataParallelModes(unittest.TestCase):
    """DDP (replicate) and HSDP (hybrid_shard) semantics.

    Mirrors simplefsdp's ``data_parallel`` modes: DDP keeps parameters
    replicated and all-reduces gradients; HSDP shards on the ``fsdp`` axis and
    reduce-scatters then all-reduces (average across both axes).
    """

    def test_ddp_replicates_params_and_all_reduces_grads(self):
        """Test DDP: no param sharding / all_gather, grads all-reduced."""
        cfg = PassConfig(fsdp_enabled=True, dp_mode="ddp", dp_replicate_degree=2)
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)

        with _patch_dist(world_size=2, rank=0, initialized=True):
            result = pas.run(
                gm,
                cfg,
                model=model,
                fsdp_group_name="fsdp",
                dp_replicate_group_name="dp_replicate",
            )

        self.assertIs(result, gm, "run() should return the same graph_module")
        # Parameters stay replicated (no shard axis under DDP).
        self.assertEqual(tuple(model.weight.shape), (4, 4))
        self.assertEqual(tuple(model.bias.shape), (4,))
        self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 0)
        self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 0)
        # One all_reduce (+ wait) per gradient.
        self.assertEqual(_count_targets(gm, "all_reduce"), 2)
        self.assertEqual(_count_targets(gm, "wait_tensor"), 2)
        # DDP grads average over the replicate axis (matching torch DDP).
        self.assertEqual(
            set(_reduce_ops(gm, "all_reduce")),
            {"avg"},
            "DDP grads must all_reduce with 'avg', not 'sum'",
        )

    def test_hsdp_shards_params_and_reduces_both_axes(self):
        """Test HSDP: params shard on fsdp, grads reduce_scatter + all_reduce."""
        cfg = PassConfig(
            fsdp_enabled=True,
            dp_mode="hsdp",
            fsdp_degree=2,
            dp_replicate_degree=2,
        )
        pas = FSDPPass()
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)

        with _patch_dist(world_size=4, rank=0, initialized=True):
            result = pas.run(
                gm,
                cfg,
                model=model,
                fsdp_group_name="fsdp",
                dp_replicate_group_name="dp_replicate",
            )

        self.assertIs(result, gm, "run() should return the same graph_module")
        # Sharded on the fsdp axis only (replicate axis keeps the same shard).
        self.assertEqual(tuple(model.weight.shape), (2, 4))
        self.assertEqual(tuple(model.bias.shape), (2,))
        self.assertEqual(_count_targets(gm, "all_gather_into_tensor"), 2)
        self.assertEqual(_count_targets(gm, "reduce_scatter_tensor"), 2)
        # One all_reduce per gradient on top of the reduce_scatter.
        self.assertEqual(_count_targets(gm, "all_reduce"), 2)
        # 2 all_gather waits + 2 reduce_scatter waits + 2 all_reduce waits.
        self.assertEqual(_count_targets(gm, "wait_tensor"), 6)
        # Both axes average, so the step gradient is the mean over
        # fsdp_degree * dp_replicate_degree ranks.
        self.assertEqual(set(_reduce_ops(gm, "reduce_scatter_tensor")), {"avg"})
        self.assertEqual(set(_reduce_ops(gm, "all_reduce")), {"avg"})
        # HSDP's reduce_scatter (fsdp) and all_reduce (dp_replicate) run on
        # different streams: the all_reduce must consume a waited reduce_scatter
        # output, otherwise it can race the still-in-flight shard.
        self.assertEqual(
            _waited_rs_ar_chain(gm),
            2,
            "HSDP all_reduce must consume a waited reduce_scatter output",
        )


class TestFSDPPassHelpers(unittest.TestCase):
    """Pure helpers: parent extraction, trainable-state filter."""

    def test_get_parent_module_fqn(self):
        """Test the parent-module FQN is the param FQN minus the leaf."""
        pas = FSDPPass()
        self.assertEqual(
            pas._get_parent_module_fqn("layers.0.attention.wq.weight"),  # pylint: disable=protected-access
            "layers.0.attention.wq",
        )
        # A bare param name (no dot) is returned unchanged.
        self.assertEqual(
            pas._get_parent_module_fqn("weight"),  # pylint: disable=protected-access
            "weight",
        )

    def test_build_trainable_state_indices_skips_buffers_and_frozen(self):
        """Test the trainable-state filter mirrors the tracer's params list."""
        pas = FSDPPass()
        model = _MixedState()
        state_fqns = ["trainable", "frozen", "buf"]
        state_is_param = [True, True, False]

        result = pas._build_trainable_state_indices(  # pylint: disable=protected-access
            state_fqns, num_state_inputs=3, state_is_param=state_is_param, model=model
        )

        self.assertEqual(
            result,
            [0],
            (f"only the trainable param (state idx 0) should be kept, got {result}"),
        )

    def test_build_trainable_state_indices_fallback_without_model(self):
        """Test the all-trainable fallback when the model is unavailable.

        Without the model ``requires_grad`` cannot be inspected; the caller's
        grad-count check raises if the assumption is wrong, so misalignment is
        not silent.
        """
        pas = FSDPPass()
        result = pas._build_trainable_state_indices(  # pylint: disable=protected-access
            state_fqns=["a", "b", "c"],
            num_state_inputs=3,
            state_is_param=None,
            model=None,
        )
        self.assertEqual(
            result,
            [0, 1, 2],
            f"fallback should return all state indices, got {result}",
        )


class TestFsdpBucketingGroups(unittest.TestCase):
    """Bucketing resolves only the groups present in the active DP/EDP plan."""

    def test_ddp_edp_does_not_resolve_unregistered_fsdp_group(self):
        """DDP+EDP fusion must not resolve the dense-only 'fsdp' group name."""
        gm = _linear_joint_graph()
        plan = FsdpPlan({
            "weight": FsdpParamSpec("dp_replicate", 2, mode="replicate"),
            "bias": FsdpParamSpec(
                "fsdp_expert",
                2,
                replicate_group_name="fsdp_expert_replicate",
                replicate_degree=2,
            ),
        })
        mock_dist = MagicMock()
        mock_dist.is_initialized.return_value = True
        mock_dist.get_world_size.return_value = 2
        mock_dist.get_process_group_ranks.return_value = (0, 1)

        def fill_reports(output, obj, group=None):
            del group
            output[:] = [obj for _ in output]

        mock_dist.all_gather_object.side_effect = fill_reports
        resolved = []

        def resolve(name):
            if name == "fsdp":
                raise AssertionError("dense-only 'fsdp' group must not be resolved")
            resolved.append(name)
            return MagicMock()

        with (
            patch(
                "hyper_parallel.compile.passes.bucketing.bucketing_pass.dist",
                mock_dist,
            ),
            patch(
                "hyper_parallel.compile.passes.bucketing.bucketing_pass."
                "_resolve_process_group",
                side_effect=resolve,
            ),
        ):
            FsdpBucketingPass().run(
                gm,
                PassConfig(
                    fsdp_enabled=True, dp_mode="ddp", dp_replicate_degree=2
                ),
                fsdp_group_name="fsdp",
                fsdp_plan=plan,
                fsdp_unit_order={"weight": (0, 0)},
                comm_fusion=True,
            )
        self.assertEqual(set(resolved), {"dp_replicate", "fsdp_expert"})


class TestSourceGradientReductionPass(unittest.TestCase):
    """Source-layout gradient sync when dense FSDP sharding is disabled."""

    def test_scales_and_reduces_source_gradients_without_fsdp(self):
        """Apply the loss-domain scale and SUM replicated source-axis all-reduce."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        policies = dict.fromkeys(("weight", "bias"), GradientReduction("sum", 2))
        with _patch_dist(world_size=2):
            result = SourceGradientReductionPass().run(
                gm,
                PassConfig(fsdp_enabled=False),
                model=model,
                gradient_reductions=policies,
                source_gradient_groups={"bias": "tp"},
            )
        self.assertIs(result, gm)
        gm.graph.lint()
        scales = [
            node for node in gm.graph.nodes
            if node.target == torch.ops.aten.mul.Tensor
        ]
        self.assertEqual([node.args[1] for node in scales], [0.5, 0.5])
        self.assertTrue(all(
            node.meta.get("fsdp_grad_reduction_prepare") for node in scales
        ))
        self.assertTrue(all(node.meta.get("autograd_backward") for node in scales))
        source = [
            node for node in gm.graph.nodes
            if node.meta.get("comm_type") == "source_all_reduce"
        ]
        self.assertEqual(len(source), 1)
        self.assertEqual(source[0].args[1:], ("sum", "tp"))
        self.assertEqual(source[0].meta["param_name"], "bias")
        bridge = source[0].args[0]
        self.assertEqual(bridge.target, torch.ops.aten.contiguous.default)
        self.assertTrue(bridge.meta.get("fsdp_grad_reduction_prepare"))
        wait = next(
            node for node in gm.graph.nodes
            if node.meta.get("fsdp_grad_reduction_wait")
        )
        self.assertEqual(wait.meta["param_name"], "bias")
        output = next(node for node in gm.graph.nodes if node.op == "output")
        self.assertIs(output.args[0][2], wait)

    def test_skips_when_fsdp_enabled(self):
        """FSDPPass owns source reduction when dense DP is enabled."""
        gm = _linear_joint_graph()
        model = nn.Linear(4, 4)
        output = next(node for node in gm.graph.nodes if node.op == "output")
        before = output.args[0]
        with _patch_dist(world_size=2):
            SourceGradientReductionPass().run(
                gm,
                PassConfig(fsdp_enabled=True),
                model=model,
                gradient_reductions=dict.fromkeys(
                    ("weight", "bias"), GradientReduction("sum", 2)
                ),
            )
        self.assertEqual(output.args[0], before)
        self.assertEqual(_count_targets(gm, "all_reduce"), 0)


class TestGraphGradientReduction(unittest.TestCase):
    """Graph-only policies match the unchanged eager adapter contract."""

    @staticmethod
    def _source_kwargs(context, experts=("expert",)):
        """Resolve policies without constructing a model or process group."""
        compiler = object.__new__(GraphCompiler)
        compiler._mesh_context = context
        compiler.source_shard_info = None
        compiler._expert_param_names = set(experts)
        return compiler._source_reduction_kwargs()

    def test_normalization_domain_is_independent_of_ep_and_edp(self):
        """Changing expert transport cannot change the DP loss divisor."""
        for ep, edp in ((2, 4), (4, 2), (8, 1)):
            with self.subTest(ep=ep, edp=edp):
                context = MeshContext(dp_size=8, ep_size=ep, edp_shard_size=edp)
                reduction = self._source_kwargs(context)["gradient_reductions"]["expert"]
                self.assertEqual(reduction, GradientReduction("sum", 8))
                self.assertEqual(reduction.scale, 0.125)
                self.assertEqual(self._source_kwargs(context, experts=()), {})
                self.assertEqual(GradientReduction(), GradientReduction("avg", 1))

    def test_existing_loss_replica_semantics_are_preserved(self):
        """CP and replicated TP losses retain the eager loss domain."""
        context = MeshContext(dp_size=2, cp_size=2, tp_size=2)
        self.assertEqual(self._source_kwargs(context)["gradient_reductions"]["expert"].divisor, 8)
        context.loss_parallel = True
        self.assertEqual(self._source_kwargs(context)["gradient_reductions"]["expert"].divisor, 4)
        self.assertIsNone(GradientReduction("sum").scale)

    def test_graph_policy_matches_eager_setter_values_and_order(self):
        """Graph divisors agree with eager for expert and loss-replica domains."""
        manager = object.__new__(FSDP2Manager)
        contexts = [MeshContext(dp_size=8, ep_size=ep, edp_shard_size=edp)
                    for ep, edp in ((2, 4), (4, 2), (8, 1))]
        contexts.extend((MeshContext(dp_size=2, cp_size=2, tp_size=2),
                         MeshContext(dp_size=2, cp_size=2, tp_size=2, loss_parallel=True), MeshContext()))
        for context in contexts:
            with self.subTest(dp=context.dp_size, cp=context.cp_size, tp=context.tp_size,
                              ep=context.ep_size, loss_parallel=context.loss_parallel):
                manager.mesh_context = context
                module = MagicMock()
                self.assertFalse(manager._configure_source_layout_gradient_scaling(module, None))
                self.assertEqual(module.mock_calls, [])
                reduction = self._source_kwargs(context)["gradient_reductions"]["expert"]
                scaled = manager._configure_source_layout_gradient_scaling(module, {"expert": object()})
                calls = [call.set_reduce_op_type("sum", recurse=False)]
                if reduction.scale is not None:
                    calls.append(call.set_gradient_scaling_factor(reduction.scale))
                self.assertEqual(scaled, reduction.scale is not None)
                self.assertEqual(module.mock_calls, calls)

    def test_invalid_policy_is_rejected(self):
        """Reject invalid operations and divisors before graph lowering."""
        for divisor in (0, -1, True, 2.5):
            with self.subTest(divisor=divisor), self.assertRaisesRegex(ValueError, "positive integer"):
                GradientReduction("sum", divisor)
        with self.assertRaisesRegex(ValueError, "'avg' or 'sum'"):
            GradientReduction("max")


if __name__ == "__main__":
    unittest.main()
