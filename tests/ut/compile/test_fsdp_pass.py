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

import copy
import operator
import unittest
from contextlib import contextmanager
from typing import Any, Iterator
from unittest.mock import MagicMock, call, patch


import torch
from torch import fx, nn
from torch._subclasses import FakeTensorMode

from hyper_parallel.compile.compiler import GraphCompiler, _reusable_shard_slots
from hyper_parallel.compile.gradient_accumulation import (
    GradientSchedule, _fuse_weight_gradient, _owns_gradient_storage,
)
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
    _GradReductionInfo, _PaddedParam, _free_tensor_storage,
)
from hyper_parallel.compile.passes.pipeline import PassPipeline
from hyper_parallel.compile.tracer.graph_tracer import _build_accumulation_graph, trace_model_graph
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import MeshContext
from tests.common.fsdp_saved_views import (
    LateSliceLoss,
    SavedSiblingLoss,
    bind_input_loss,
    check_bound_input,
    check_identity_readers,
    check_late_slices,
    check_rebound_parameter,
    check_rebound_readers,
    dequantized_view_loss,
    functional_set_loss,
    lifted_view_loss,
    output_view_loss,
    rebound_parameter_loss,
    rebound_view_loss,
    shared_view_loss,
    unsafe_split_loss,
)
from tests.common.mark_utils import arg_mark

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


def _mock_gather(x, degree, group):
    del group
    return torch.cat([x] * degree, dim=0)


def _mock_scatter(x, op, degree, group):
    del group
    return x.chunk(degree)[0] * (degree if op == "sum" else 1)


def _mock_source(x, op, group):
    del op, group
    return x * 2


class _SavedViewLoss(torch.autograd.Function):
    """Scalar loss whose unit-cotangent gradient is the saved view itself."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        """Save the unmodified input for backward."""
        ctx.save_for_backward(value)
        return value.square().sum() / 2

    @staticmethod
    def backward(ctx: Any, _cotangent: torch.Tensor) -> torch.Tensor:
        """Return the saved value directly for the sole scalar root."""
        return ctx.saved_tensors[0]


class TestFSDPPassRunSharding(unittest.TestCase):
    """``FSDPPass.run`` shards the live model and inserts collectives."""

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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_accumulation_uses_final_wait_after_shard_and_source_reduction(self) -> None:
        """
        Feature: In-graph FSDP gradient accumulation.
        Description: Apply both FSDP and source gradient reductions to a linear layer.
        Expectation: Each add follows its final wait without reordering collectives.
        """
        model = nn.Linear(4, 3)
        joint = trace_model_graph(model, lambda m, x: m(x).sum(), {"x": torch.randn(2, 4)})
        with _patch_dist():
            FSDPPass().run(
                joint.graph_module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp",
                gradient_reductions={"bias": GradientReduction("sum", 2)}, source_gradient_groups={"bias": "tp"},
            )
        variant = _build_accumulation_graph(joint)
        original = list(joint.graph_module.graph.nodes)
        nodes = list(variant.graph.nodes)
        adds = [n for n in nodes if n.target == torch.ops.aten.add_.Tensor]
        self.assertEqual(len(adds), 2)
        self.assertEqual(len(nodes[-1].args[0]), 1)
        self.assertEqual(len(original[-1].args[0]), 3)
        self.assertEqual(
            [n.target for n in nodes if n.op == "call_function" and n not in adds],
            [n.target for n in original if n.op == "call_function"],
        )
        self.assertEqual([n.args[1].name for n in adds], [n.name for n in original[-1].args[0][1:]])
        for add in adds:
            self.assertIn("wait_tensor", str(add.args[1].target))
            self.assertIs(add.prev, add.args[1])
        self.assertEqual(adds[0].args[1].args[0].meta["comm_type"], "fsdp_reduce_scatter")
        self.assertEqual(adds[1].args[1].args[0].meta["comm_type"], "source_all_reduce")

    def test_first_microbatch_adopts_only_final_owned_shards(self) -> None:
        """
        Feature: Reuse of optimizer-ready shards.
        Description: Exercise RS and source AR outputs with new, shared and incompatible storage.
        Expectation: First-step buffers are adopted only when safe and are never replaced by a later gradient.
        """
        model = nn.Linear(4, 4)
        compiler = GraphCompiler(model, lambda m, x: m(x).sum(), PassConfig(), device=torch.device("cpu"))
        joint = trace_model_graph(model, compiler.train_fn, {"x": torch.randn(2, 4)})
        with _patch_dist():
            FSDPPass().run(
                joint.graph_module, PassConfig(fsdp_degree=2), model=model, fsdp_group_name="fsdp",
                gradient_reductions={"bias": GradientReduction("sum", 2)}, source_gradient_groups={"bias": "tp"},
            )
        compiler._joint_graph = joint
        compiler._reusable_grad_slots = _reusable_shard_slots(joint)
        self.assertEqual(compiler._reusable_grad_slots, {0, 1})
        compiler.set_requires_replica_sync(None, new_step=True)
        weight, bias = torch.ones_like(model.weight), torch.ones_like(model.bias)
        compiler._accumulate_grads([weight, bias])
        self.assertIs(model.weight.grad, weight)
        self.assertIs(model.bias.grad, bias)
        model.bias.grad = None
        compiler.set_requires_replica_sync(None, new_step=False)
        next_bias = torch.ones_like(bias)
        compiler._accumulate_grads([torch.ones_like(weight), next_bias])
        self.assertIs(model.weight.grad, weight)
        torch.testing.assert_close(weight, torch.full_like(weight, 2))
        self.assertIsNot(model.bias.grad, next_bias)

        model.zero_grad(set_to_none=True)
        compiler.set_requires_replica_sync(None, new_step=True)
        transposed = torch.empty_strided((2, 4), (1, 2)).normal_()
        bucket_view = torch.ones(6)[:2]
        compiler._accumulate_grads([transposed, bucket_view])
        self.assertEqual(model.weight.grad.stride(), model.weight.stride())
        torch.testing.assert_close(model.weight.grad, transposed)
        bucket_view.zero_()
        torch.testing.assert_close(model.bias.grad, torch.ones_like(bias))

        output = joint.graph_module.graph.find_nodes(op="output")[0]
        loss, weight_wait, bias_wait = output.args[0]
        output.args = ((loss, weight_wait, bias_wait, weight_wait),)
        self.assertEqual(_reusable_shard_slots(joint), {1})
        with joint.graph_module.graph.inserting_before(output):
            joint.graph_module.graph.call_function(torch.ops.aten.alias.default, (bias_wait,))
        self.assertFalse(_reusable_shard_slots(joint))

    def test_delayed_reduction_schedule(self) -> None:
        """
        Feature: Step-local FSDP gradient accumulation.
        Description: Execute four microbatches with mock collectives, a padded parameter and a source reduction.
        Expectation: Respect parameter lifetime and reduce once while preserving metrics and step boundaries.
        """
        for reshard in (False, True):
            with self.subTest(reshard=reshard):
                self._check_delayed_schedule(reshard)

    def test_parameter_alias_edges(self) -> None:
        """Only propagate storage through matching arguments and selected results."""
        graph = fx.Graph()
        weight = graph.placeholder("weight")
        other = graph.placeholder("other")
        aten = torch.ops.aten
        view = graph.call_function(aten.view.default, (weight, [2]))
        unsafe = graph.call_function(aten._unsafe_view.default, (), {"self": view, "size": [2]})
        parts = graph.call_function(aten.split.Tensor, (unsafe, 1))
        pick = graph.call_function(operator.getitem, (parts, 0))
        write = graph.call_function(aten.add_.Tensor, (pick, other))
        graph.call_function(aten.clone.default, (write,))
        outputs = graph.call_function(aten.sort.values, (other,), {"values": weight, "indices": other})
        values = graph.call_function(operator.getitem, (outputs, 0))
        graph.call_function(operator.getitem, (outputs, -1))
        graph.call_function(operator.getitem, (other, weight))
        selected = graph.call_function(operator.getitem, ((weight, other), 0))
        graph.call_function(operator.getitem, ((weight, other), 1))
        for args, kwargs in (((other, unsafe), {}), ((other,), {"other": unsafe})):
            read = graph.call_function(aten.add_.Tensor, args, kwargs)
            graph.call_function(aten.sum.default, (read,))
            order = {node: i for i, node in enumerate(graph.nodes)}
            fsdp = FSDPPass()
            aliases = {view, unsafe, parts, pick, write, outputs, values, selected}
            self.assertEqual(fsdp._alias_descendants(weight), aliases)
            self.assertFalse(fsdp._cloneable(write))
            self.assertIs(fsdp._last_data_reader(weight, order, backward=False), read)

        fsdp = FSDPPass()
        for target in (aten.set.source_Tensor, aten.set_.source_Tensor):
            binding = graph.call_function(target, (), {"self": other, "source": weight})
            self.assertIn(binding, fsdp._alias_descendants(weight))
            self.assertNotIn(binding, fsdp._alias_descendants(other))
            self.assertFalse(fsdp._cloneable(binding))
            order = {node: i for i, node in enumerate(graph.nodes)}
            if target is aten.set_.source_Tensor:
                self.assertIsNone(fsdp._last_data_reader(other, order, backward=False))
                self.assertIsNone(fsdp._last_data_reader(weight, order, backward=False))
            else:
                self.assertIs(fsdp._last_data_reader(other, order, backward=False), binding)

    def test_set_target_ownership(self) -> None:
        """Only an independent temporary can give up the rebound storage."""
        graph = fx.Graph()
        source = graph.placeholder("weight")
        state = graph.get_attr("buffer")
        temporary = graph.call_function(torch.ops.aten.empty_like.default, (source,))
        updated = graph.call_function(torch.ops.aten.zero_.default, (state,))
        identity = graph.call_function(torch.ops.aten.dequantize.self, (state,))
        for target in (temporary, state, updated, identity):
            binding = graph.call_function(torch.ops.aten.set_.source_Tensor, (target, source))
            order = {node: i for i, node in enumerate(graph.nodes)}
            reader = FSDPPass()._last_data_reader(source, order, backward=False)
            self.assertIs(reader, binding if target is temporary else None)
            graph.erase_node(binding)

    def test_dequantize_input_chain(self) -> None:
        """Accept equivalent detach lowerings and reject unrelated storage or premature release."""
        aten = torch.ops.aten
        for op in (aten.alias.default, aten.detach.default):
            for independent in (False, True):
                with self.subTest(op=op, independent=independent):
                    graph = fx.Graph()
                    launch = graph.placeholder("gather")
                    launch.meta["comm_type"] = "fsdp_all_gather"
                    wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (launch,))
                    view = graph.call_function(aten._unsafe_view.default, (wait, [2]))
                    detached = graph.call_function(op, (view,))
                    converted = graph.call_function(aten.dequantize.self, (detached,))
                    first = graph.call_function(aten.mul.Tensor, (converted, wait))
                    free = graph.call_function(_free_tensor_storage, (wait,))
                    free.meta["comm_type"] = "fsdp_reshard_free"
                    if not independent:
                        launch = graph.call_function(aten.clone.default, (first,))
                        launch.meta["comm_type"] = "fsdp_all_gather_backward"
                        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (launch,))
                        view = graph.call_function(aten._unsafe_view.default, (wait, [2]))
                        detached = graph.call_function(op, (view,))
                        converted = graph.call_function(aten.dequantize.self, (detached,))
                    last = graph.call_function(aten.mul.Tensor, (converted, 1))
                    last.meta["autograd_backward"] = True
                    if not independent:
                        release = graph.call_function(_free_tensor_storage, (wait,))
                        release.meta["comm_type"] = "fsdp_reshard_free_backward"
                    graph.output(last)
                    module = fx.GraphModule(nn.Module(), graph)
                    check_identity_readers(module, True, independent)
                    detached.target = aten.clone.default
                    with self.assertRaises(AssertionError):
                        check_identity_readers(module, True, independent)
                    detached.target = op
                    first.prepend(free)
                    with self.assertRaises(AssertionError):
                        check_identity_readers(module, True, independent)

    def test_dequantize_storage(self) -> None:
        """Only the identity conversion shares input storage."""
        graph = fx.Graph()
        source = graph.placeholder("source")
        result = graph.call_function(torch.ops.aten.dequantize.self, (), {"self": source})
        for dtype in (torch.float32, torch.float16):
            value = torch.ones(2, dtype=dtype)
            source.meta["val"] = value
            shares = torch._C._is_alias_of(value, value.dequantize())
            self.assertEqual(shares, dtype == torch.float32)
            self.assertEqual(result in FSDPPass()._alias_descendants(source), shares)

    def test_saved_unsafe_view_lifetime(self) -> None:
        """Check both specialized graphs before executing any storage release."""
        model = nn.Module()
        model.w = nn.Parameter(torch.ones(2))

        def loss(module):
            return _SavedViewLoss.apply(torch.ops.aten._unsafe_view.default(module.w, [2]))

        joint = trace_model_graph(model, loss, {})
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        aten = torch.ops.aten
        c10d = torch.ops._c10d_functional
        for phase, sink in (("first", aten._to_copy.default), ("last", aten.add_.Tensor)):
            module = plan.graphs[phase] = plan._build(phase)
            nodes = list(module.graph.nodes)
            forward, backward = [n for n in nodes if n.target == aten._unsafe_view.default]
            release, release_bw = [n for n in nodes if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
            reader, = [n for n in nodes if forward in n.all_input_nodes]
            update, = [n for n in nodes if n.target == sink]
            for view, free, is_backward in ((forward, release, False), (backward, release_bw, True)):
                wait = view.args[0]
                self.assertEqual(wait.target, c10d.wait_tensor)
                self.assertEqual(wait.args[0].target, c10d.all_gather_into_tensor)
                self.assertIs(free.args[0], wait)
                for node in (wait.args[0], wait, view, free):
                    self.assertEqual(bool(node.meta.get("autograd_backward")), is_backward)
            self.assertLess(nodes.index(reader), nodes.index(release))
            self.assertLess(nodes.index(release), nodes.index(backward.args[0].args[0]))
            grad = update.args[-1]
            while grad.target in (aten.view.default, aten.detach.default):
                grad = grad.args[0]
            self.assertIs(grad, backward)
            self.assertLess(nodes.index(update), nodes.index(release_bw))
            reductions = [n for n in nodes if n.target == c10d.reduce_scatter_tensor]
            self.assertEqual(len(reductions), int(phase == "last"))
            if reductions:
                self.assertIs(reductions[0].args[0].args[0], update)
                wait, = reductions[0].users
                self.assertEqual(wait.target, c10d.wait_tensor)
                self.assertLess(nodes.index(wait), nodes.index(release_bw))
            self._replace_collectives(module)
        with torch.no_grad():
            for index in range(2):
                outputs, publish = plan.run([model.w], index, 2)
                self.assertEqual(publish, bool(index))
                self.assertEqual(outputs[0].item(), 1.0)
            self.assertEqual(outputs[1].item(), 2.0)

    def test_parameter_storage_bindings(self) -> None:
        """Guard both operands before replaying set and set_ with simulated peers."""
        for case in ("temporary", "self_first", "source_first", "clone", "external", "bind_input"):
            with self.subTest(case=case):
                self._check_storage_binding(case)

    def _check_storage_binding(self, case: str) -> None:
        model = nn.Module()
        if case == "self_first":
            model.other = nn.Parameter(torch.ones(4))
        model.w = nn.Parameter(torch.ones(2))
        if case == "source_first":
            model.other = nn.Parameter(torch.ones(4))
        inplace = case in ("clone", "external")
        inputs = {"source": torch.ones(2)} if case in ("external", "bind_input") else {}

        loss = rebound_parameter_loss if inplace else functional_set_loss
        if case == "bind_input":
            loss = bind_input_loss
        reference = copy.deepcopy(model)
        joint = trace_model_graph(model, loss, inputs)
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        for phase in ("single", "first", "last"):
            module = plan.module if phase == "single" else plan._build(phase)
            module.graph.lint()
            if case == "bind_input":
                check_bound_input(module)
            elif inplace:
                check_rebound_parameter(module)
            else:
                check_rebound_readers(module, functional=True)
            plan.graphs[phase] = module
        for module in plan.graphs.values():
            self._replace_collectives(module)
        for count in (1, 2):
            for value in (1.0, 0.75, 0.5625):
                with torch.no_grad():
                    model.w.fill_(value)
                    reference.w.fill_(value)
                if inputs:
                    inputs["source"] = torch.full((2,), value + 1)
                expected = loss(reference, **copy.deepcopy(inputs))
                grads = torch.autograd.grad(expected, tuple(reference.parameters()))
                with torch.no_grad():
                    for index in range(count):
                        outputs, publish = plan.run([*model.parameters(), *inputs.values()], index, count)
                        self.assertEqual(publish, index + 1 == count)
                        self.assertEqual(outputs[0].item(), expected.item())
                        if case == "bind_input":
                            self.assertGreaterEqual(inputs["source"].untyped_storage().nbytes(), 8)
                            self.assertEqual(inputs["source"].tolist(), [value] * 2)
                        elif inputs:
                            self.assertEqual(inputs["source"].tolist(), [value + 1] * 2)
                    for actual, grad in zip(outputs[1:], grads, strict=True):
                        self.assertEqual(actual.tolist(), (grad.chunk(2)[0] * count).tolist())

    def test_split_and_output_view_lifetimes(self) -> None:
        """Check storage lifetime before running either schedule with simulated peers."""
        for case in ("split", "split_with_sizes", "lift", "dequantize", "set_", "late_slice", "loss", "metric"):
            with self.subTest(case=case):
                self._check_view_lifetime(case)

    def _check_view_lifetime(self, case: str) -> None:
        model = nn.Module()
        model.w = nn.Parameter(torch.ones(2))
        if case == "late_slice":
            model.loss = LateSliceLoss()
            for weight in (1.0, 0.75, 0.5625):
                full = torch.full((2,), weight, requires_grad=True)
                eager_loss = model.loss(full)
                self.assertEqual(eager_loss.item(), weight ** 2)
                self.assertEqual(torch.autograd.grad(eager_loss, full)[0].tolist(), [weight, weight])
        is_quadratic = case in ("split", "split_with_sizes", "lift", "dequantize", "set_", "late_slice")

        def loss(module):
            if case == "late_slice":
                return module.loss(module.w)
            if case == "dequantize":
                return dequantized_view_loss(module)
            if case == "lift":
                return lifted_view_loss(module)
            if case == "set_":
                return rebound_view_loss(module)
            if is_quadratic:
                return unsafe_split_loss(module, with_sizes=case == "split_with_sizes")
            return output_view_loss(module, case == "metric")

        if case == "set_":
            with torch.no_grad():
                self.assertTrue(torch._C._is_alias_of(model.w, torch.empty_like(model.w).set_(model.w)))
            eager_loss = loss(model)
            self.assertEqual(eager_loss.item(), 2.0)
            self.assertEqual(torch.autograd.grad(eager_loss, model.w)[0].tolist(), [1.0, 1.0])
        joint = trace_model_graph(model, loss, {})
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        for phase in ("single", "first", "last"):
            module = plan.module if phase == "single" else plan._build(phase)
            module.graph.lint()
            nodes = list(module.graph.nodes)
            if case == "late_slice":
                check_late_slices(module)
            elif case in ("lift", "dequantize"):
                check_identity_readers(module, dequantize=case == "dequantize")
            elif case == "set_":
                check_rebound_readers(module)
            elif is_quadratic:
                self._check_split_readers(nodes, with_sizes=case == "split_with_sizes")
            else:
                metric_index = 1 if phase == "first" else 2
                view = nodes[-1].args[0][metric_index if case == "metric" else 0]
                self.assertEqual(view.target, torch.ops.aten.select.int)
                wait = view.args[0]
                self.assertEqual(wait.target, torch.ops._c10d_functional.wait_tensor)
                self.assertFalse(any(n.meta.get("comm_type") == "fsdp_reshard_free" for n in wait.users))
            plan.graphs[phase] = module
        for module in plan.graphs.values():
            self._replace_collectives(module)
        with torch.no_grad():
            for count in (1, 2):
                for weight in (1.0, 0.75, 0.5625):
                    model.w.fill_(weight)
                    for index in range(count):
                        outputs, publish = plan.run([model.w], index, count)
                        self.assertEqual(publish, index == count - 1)
                        if case in ("set_", "dequantize"):
                            self.assertEqual(outputs[0].item(), 2 * weight ** 2)
                        elif is_quadratic:
                            self.assertEqual(outputs[0].item(), weight ** 2)
                        else:
                            pair = (weight, weight + 1)
                            actual = (outputs[0].item(), outputs[-1].item())
                            self.assertEqual(actual, pair[::-1] if case == "metric" else pair)
                    grad = weight if is_quadratic else float(case == "loss")
                    self.assertEqual(outputs[1].item(), count * grad)

    def _check_split_readers(self, nodes: list[fx.Node], with_sizes: bool) -> None:
        aten = torch.ops.aten
        target = aten.unsafe_split_with_sizes.default if with_sizes else aten.unsafe_split.Tensor
        splits = [n for n in nodes if n.target == target]
        self.assertEqual(len(splits), 2)
        for backward, split in enumerate(splits):
            view = split.args[0]
            self.assertEqual(view.target, aten._unsafe_view.default)
            wait = view.args[0]
            self.assertEqual(wait.target, torch.ops._c10d_functional.wait_tensor)
            gather = "fsdp_all_gather_backward" if backward else "fsdp_all_gather"
            self.assertEqual(wait.args[0].meta["comm_type"], gather)
            free, = [n for n in wait.users if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
            picks = set(split.users)
            self.assertEqual({n.args[1] for n in picks if n.target == operator.getitem}, {0, 1})
            if not backward:
                self.assertTrue(picks <= FSDPPass()._alias_descendants(wait))
                self.assertLess(nodes.index(free), nodes.index(splits[1].args[0].args[0].args[0]))
            for pick in picks:
                reader, = pick.users
                self.assertEqual(reader.target, aten.pow.Tensor_Scalar)
                self.assertEqual(bool(reader.meta.get("autograd_backward")), bool(backward))
                self.assertLess(nodes.index(reader), nodes.index(free))

    def test_retained_sibling_write_before_accumulation(self) -> None:
        """Both delayed phases must read the saved view after its sibling writes."""
        for reshard in (False, True):
            for read_weight in (False, True):
                with self.subTest(reshard=reshard, read_weight=read_weight):
                    self._check_saved_sibling(reshard, read_weight)

    def _check_saved_sibling(self, reshard: bool, read_weight: bool) -> None:
        model = nn.Module()
        model.w = nn.Parameter(torch.ones(2))
        joint = trace_model_graph(model, lambda m: SavedSiblingLoss.apply(m.w, read_weight), {})
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True, fsdp_reshard_after_forward=reshard,
                            fsdp_reshard_after_backward=True)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        aten = torch.ops.aten
        for phase, target in (("first", aten._to_copy.default), ("last", aten.add_.Tensor)):
            module = plan.graphs[phase] = plan._build(phase)
            nodes = list(module.graph.nodes)
            saved, sibling = [n for n in nodes if n.target == aten._unsafe_view.default]
            self.assertIs(saved.args[0], sibling.args[0])
            writer, = sibling.users
            self.assertEqual(writer.target, aten.add_.Tensor)
            update, = [n for n in nodes if n.target == target and n.meta.get("autograd_backward")]
            self.assertLess(nodes.index(writer), nodes.index(update))
            grad = update.args[-1]
            self.assertEqual(grad.target, aten.alias.default)
            while grad.target in (aten.alias.default, aten.detach.default, aten.view.default):
                grad = grad.args[0]
            self.assertIs(grad, saved)
            self._replace_collectives(module)
        with torch.no_grad():
            for loss, grad, weight in ((4.0, 4.0, 0.5), (2.25, 3.0, 0.125)):
                for index in range(2):
                    outputs, publish = plan.run([model.w], index, 2)
                    self.assertEqual(publish, bool(index))
                    self.assertEqual(outputs[0].item(), loss)
                self.assertEqual(outputs[1].item(), grad)
                model.w.add_(outputs[1], alpha=-0.125)
                self.assertEqual(model.w.item(), weight)

    def test_saved_parameter_sibling_writes(self) -> None:
        """Preserve writes with unused results while allowing read-only views to reshard."""
        for case in ("direct", "list", "readonly"):
            with self.subTest(case=case):
                self._check_sibling_write(case)

    def _check_sibling_write(self, case: str) -> None:
        model = nn.Module()
        model.w = nn.Parameter(torch.ones(2))
        aten = torch.ops.aten

        def loss(module):
            view = aten._unsafe_view.default(module.w, [2])
            if case == "list":
                torch._foreach_add_([view], 1.0)
            elif case == "direct":
                view.add_(1.0)
            else:
                torch.ones_like(module.w).add_(view)
            return _SavedViewLoss.apply(module.w)

        joint = trace_model_graph(model, loss, {})
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        for phase in ("first", "last"):
            module = plan.graphs[phase] = plan._build(phase)
            module.graph.lint()
            nodes = list(module.graph.nodes)
            view, = [n for n in nodes if n.target == aten._unsafe_view.default]
            writer, = view.users
            self.assertIn(writer.target, (aten.add_.Tensor, aten._foreach_add_.Scalar))
            self.assertFalse(writer.users)
            gathers = [n for n in nodes if n.meta.get("comm_type") == "fsdp_all_gather_backward"]
            self.assertEqual(len(gathers), int(case == "readonly"))
            if case != "readonly":
                saved, = [n for n in nodes if n.target == aten.alias.default and n.args[0] is view.args[0]]
                self.assertLess(nodes.index(writer), nodes.index(saved))
                self.assertTrue(saved.meta["autograd_backward"])
            self._replace_collectives(module)

        reference = nn.Module()
        for weight in (1.0, 0.5, 0.125):
            reference.w = nn.Parameter(torch.full((2,), weight))
            expected_loss = loss(reference)
            expected_grad, = torch.autograd.grad(expected_loss, reference.w)
            with torch.no_grad():
                model.w.fill_(weight)
                for index in range(2):
                    outputs, publish = plan.run([model.w], index, 2)
                    self.assertEqual(outputs[0].item(), expected_loss.item())
                    self.assertEqual(publish, bool(index))
                self.assertEqual(outputs[1].item(), 2 * expected_grad[0].item())
                self.assertEqual(model.w.item(), weight)

    def test_shared_view_reduction_lifetime(self) -> None:
        """Both independent aliases must finish reading before their common storage is released."""
        model = nn.Module()
        for name in "abw":
            model.register_parameter(name, nn.Parameter(torch.ones(2)))
        joint = trace_model_graph(model, shared_view_loss, {})
        config = PassConfig(fsdp_degree=2, defer_shard_reduction=True)
        self.assertTrue(config.fsdp_overlap_grad_reduce)
        with _patch_dist():
            PassPipeline.from_config(config).run(joint.graph_module, model=model, fsdp_group_name="fsdp")
        plan = GradientSchedule(joint, config)
        aten = torch.ops.aten
        c10d = torch.ops._c10d_functional
        for phase in ("single", "first", "last"):
            module = plan.module if phase == "single" else plan._build(phase)
            module.graph.lint()
            nodes = list(module.graph.nodes)
            views = [n for n in nodes if n.target == aten._unsafe_view.default and n.meta.get("autograd_backward")]
            self.assertEqual(len(views), 2)
            root = views[0].args[0]
            self.assertIs(views[1].args[0], root)
            free, = [n for n in root.users if n.meta.get("comm_type") == "fsdp_reshard_free_backward"]
            reductions = [n for n in nodes if n.target == c10d.reduce_scatter_tensor]
            self.assertEqual(len(reductions), 0 if phase == "first" else 3)
            for view in views:
                source = view
                if phase != "single":
                    target = aten._to_copy.default if phase == "first" else aten.add_.Tensor
                    source, = [n for n in view.users if n.target == target]
                    self.assertLess(nodes.index(source), nodes.index(free))
                if phase != "first":
                    launch, = [n for n in reductions if n.args[0].args[0] is source]
                    wait, = launch.users
                    self.assertEqual(wait.target, c10d.wait_tensor)
                    self.assertLess(nodes.index(wait), nodes.index(free))
            plan.graphs[phase] = module
        for module in plan.graphs.values():
            self._replace_collectives(module)
        with torch.no_grad():
            for count in (1, 2):
                for index in range(count):
                    outputs, publish = plan.run(list(model.parameters()), index, count)
                    self.assertEqual(outputs[0].item(), 4.0)
                    self.assertEqual(publish, index == count - 1)
                self.assertEqual([g.item() for g in outputs[1:]], [count, count, 2 * count])

    def _check_delayed_schedule(self, reshard: bool) -> None:
        """Compare delayed gradients with a reference step for the selected parameter lifetime."""
        model = nn.Linear(4, 3)
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        def _train(module, x):
            # mHC initializes the first stream through a view. Its write has
            # no direct users, but every microbatch must see the initialized mix.
            mix = torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)
            mix[:, 0].fill_(1.0)
            loss = module(x * mix[:, :1]).sum()
            return loss, {"metric": loss + 1}

        joint = trace_model_graph(model, _train, {"x": x})
        config = PassConfig(
            fsdp_degree=2, fsdp_reshard_after_forward=False,
            defer_shard_reduction=True, fsdp_reshard_after_backward=reshard,
        )
        with _patch_dist():
            FSDPPass().run(
                joint.graph_module, config, model=model, fsdp_group_name="fsdp",
                gradient_reductions={"bias": GradientReduction("sum", 2)}, source_gradient_groups={"bias": "tp"},
            )
        plan = GradientSchedule(joint, config)
        self._mock_delayed_collectives(plan)
        with torch.no_grad():
            for count in (1, 2, 4):
                expected = []
                for index in range(count):
                    inputs = [model.weight, model.bias, x + index]
                    reference = joint.graph_module(*inputs)
                    expected.append(reference[1:3])
                    state = plan._state
                    outputs, publish = plan.run(inputs, index, count)
                    if count > 1 and 0 < index < count - 1:
                        self.assertIs(state, plan._state)
                        self.assertEqual(len(state), 2 if reshard else 4)
                    if index == count - 1:
                        self.assertFalse(state)
                    self.assertEqual(publish, index == count - 1)
                    torch.testing.assert_close(outputs[0], reference[0], rtol=0, atol=0)
                    torch.testing.assert_close(outputs[-1], reference[-1], rtol=0, atol=0)
                for grad, values in zip(outputs[1:-1], zip(*expected)):
                    torch.testing.assert_close(grad, sum(values), rtol=0, atol=0)
                self.assertFalse(plan._state)
            plan.run(inputs, 0, 4)
            with self.assertRaisesRegex(ValueError, "Out-of-order"):
                plan.run(inputs, 2, 4)
            self.assertFalse(plan._state)

    def _mock_delayed_collectives(self, plan: GradientSchedule) -> None:
        """Check collective placement in all phases before replacing communication with CPU ops."""
        c10d = torch.ops._c10d_functional
        for phase in ("first", "repeat", "last"):
            plan.graphs[phase] = plan._build(phase)
        for phase, module in plan.graphs.items():
            targets = [node.target for node in module.graph.nodes]
            self.assertIn(torch.ops.aten.fill_.Scalar, targets)
            gathers = 2 if plan.config.fsdp_reshard_after_backward or phase == "first" else 0
            self.assertEqual(targets.count(c10d.all_gather_into_tensor), gathers)
            self.assertEqual(targets.count(c10d.reduce_scatter_tensor), 2 if phase == "last" else 0)
            self.assertEqual(targets.count(c10d.all_reduce), int(phase == "last"))
        for module in [plan.module, *plan.graphs.values()]:
            self._replace_collectives(module)

    @staticmethod
    def _replace_collectives(module: fx.GraphModule) -> None:
        """Simulate identical peers for an FSDP graph on CPU."""
        c10d = torch.ops._c10d_functional
        replacements = {
            c10d.all_gather_into_tensor: _mock_gather,
            c10d.reduce_scatter_tensor: _mock_scatter,
            c10d.all_reduce: _mock_source,
            c10d.wait_tensor: torch.clone,
        }
        for node in module.graph.nodes:
            node.target = replacements.get(node.target, node.target)
        module.recompile()

    def test_fp32_pair_reduces_promoted_weight_and_bias(self) -> None:
        """Preserve small BF16 contributions when the last graph promotes and reduces both gradients."""
        model = nn.Linear(4, 4)
        module = _linear_joint_graph()
        config = PassConfig(
            fsdp_degree=2, defer_shard_reduction=True, gradient_accumulation={"accumulation_dtype": "float32"},
        )
        with _patch_dist():
            FSDPPass().run(module, config, model=model, fsdp_group_name="fsdp")
        joint = MagicMock(graph_module=module, param_names=module.state_fqns, example_inputs=())
        plan = GradientSchedule(joint, config)
        self._replace_collectives(module)
        inputs = [model.weight, model.bias, torch.ones(4)]
        weight = torch.full((4, 4), 256, dtype=torch.bfloat16)
        bias = torch.full((4,), 512, dtype=torch.bfloat16)
        with torch.no_grad():
            first, publish = plan.run([*inputs, weight, bias], 0, 2)
            self.assertFalse(publish)
            self.assertEqual(len(first), 1)
            self.assertEqual([g.dtype for g in plan._state.values()], [torch.bfloat16, torch.bfloat16])
            result, publish = plan.run([*inputs, torch.ones_like(weight), torch.full_like(bias, 2)], 1, 2)
        self.assertTrue(publish)
        torch.testing.assert_close(result[1], torch.full((2, 4), 257.0), rtol=0, atol=0)
        torch.testing.assert_close(result[2], torch.full((2,), 514.0), rtol=0, atol=0)
        self.assertFalse(plan._state)

    def test_first_gradient_reuse_isolates_aliases(self) -> None:
        """Adopt a private transpose, but protect inputs, gathered parameters, metrics and sibling views."""
        aten = torch.ops.aten
        graph = fx.Graph()
        x = graph.placeholder("x")
        gather = graph.call_function(aten.clone.default, (x,))
        gather.meta["comm_type"] = "fsdp_all_gather"
        param = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        private = graph.call_function(aten.clone.default, (x,))
        owned = graph.call_function(aten.t.default, (private,))
        shared = graph.call_function(aten.clone.default, (x,))
        sibling = graph.call_function(aten.t.default, (shared,))
        metric = graph.call_function(aten.clone.default, (x,))
        metric_view = graph.call_function(aten.view.default, (metric, [3, 3]))
        scalar = graph.call_function(aten.sum.dim_IntList, (x, [0, 1]))
        expanded = graph.call_function(aten.expand.default, (scalar, [3, 3]))
        raw = (owned, x, param, shared, sibling, metric_view, expanded)
        reduced = [graph.call_function(aten.mul.Tensor, (value, 1.0)) for value in raw]
        for node in reduced:
            node.meta["fsdp_grad_reduction_prepare"] = True
        graph.output((metric, *reduced))
        joint = MagicMock(graph_module=fx.GraphModule({}, graph), param_names=range(len(raw)), example_inputs=())
        config = PassConfig(fsdp_reshard_after_forward=False, fsdp_reshard_after_backward=False)
        plan = GradientSchedule(joint, config)
        data = torch.arange(9, dtype=torch.float32).view(3, 3)
        original = data.clone()

        first = plan._build("first")
        outputs = first.graph.find_nodes(op="output")[0].args[0]
        self.assertEqual(outputs[2].target, aten.t.default)
        self.assertTrue(all(node.target == aten._to_copy.default for node in outputs[3:]))
        for node in first.graph.nodes:
            if node.target == torch.ops._c10d_functional.wait_tensor:
                node.target = torch.clone
        first.recompile()
        plan.graphs["first"] = first
        (loss,), _ = plan.run([data], 0, 3)
        gathered_param = plan._state[0]
        plan.run([data], 1, 3)
        result, _ = plan.run([data], 2, 3)
        for value in (data, loss, gathered_param):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        expected = (original.t(), original, original, original, original.t(), original, original.sum().expand(3, 3))
        for actual, value in zip(result[1:], expected):
            torch.testing.assert_close(actual, value * 3, rtol=0, atol=0)

    def test_transposed_gradient_updates_producer_layout(self) -> None:
        """Accumulate into the original dense buffer and transpose only the result view."""
        graph = fx.Graph()
        source, buffer = graph.placeholder("source"), graph.placeholder("buffer")
        grad = graph.call_function(torch.ops.aten.transpose.int, (source, -2, -1))
        plan = GradientSchedule.__new__(GradientSchedule)
        plan.dtype = None
        first = plan._accumulate(graph, grad, None, promote=False, owned=True)
        self.assertIs(first, grad)
        updated = plan._accumulate(graph, grad, buffer, promote=False, owned=True)
        self.assertIs(updated.args[0].args[1], source)
        plan.dtype = torch.float32
        cast = plan._accumulate(graph, grad, None, promote=False, owned=True)
        promoted = plan._accumulate(graph, grad, None, promote=True, owned=True)
        graph.output((updated, cast, promoted))

        data = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 4)
        dest = torch.ones_like(data).transpose(-2, -1)
        output, wide, deferred = fx.GraphModule({}, graph)(data, dest)
        self.assertEqual(output.data_ptr(), dest.data_ptr())
        torch.testing.assert_close(dest, (data + 1).transpose(-2, -1), rtol=0, atol=0)
        self.assertEqual(deferred.data_ptr(), data.data_ptr())
        torch.testing.assert_close(wide, data.transpose(-2, -1).float(), rtol=0, atol=0)

    def test_duplicate_weight_extraction_prevents_reuse(self) -> None:
        """An independent dX is safe, but a second extraction of dW can escape."""
        graph = fx.Graph()
        x = graph.placeholder("x")
        backward = graph.call_function(torch.ops.aten.matmul_backward.default, (x, x, x, [True, True]))
        graph.call_function(operator.getitem, (backward, 0))
        weight = graph.call_function(operator.getitem, (backward, 1))
        grad = graph.call_function(torch.ops.aten.t.default, (weight,))
        scale = graph.call_function(torch.ops.aten.mul.Tensor, (grad, 0.5))
        self.assertTrue(_owns_gradient_storage(grad, {scale}))
        graph.call_function(operator.getitem, (backward, 1))
        self.assertFalse(_owns_gradient_storage(grad, {scale}))

    def test_wgrad_fusion_preserves_accumulator_and_single_use(self) -> None:
        """Only fuse a private rank-two matrix product and preserve its accumulation destination."""
        graph = fx.Graph()
        lhs, rhs, buffer = (graph.placeholder(name) for name in ("lhs", "rhs", "buffer"))
        product = graph.call_function(torch.ops.aten.mm.default, (lhs, rhs))
        sink = graph.call_function(torch.ops.aten.add_.Tensor, (buffer, product))
        output = graph.output((sink, product))
        x, y, z = torch.arange(6.).view(2, 3), torch.arange(12.).view(3, 4), torch.ones(2, 4)
        for node, value in ((lhs, x), (rhs, y), (product, x @ y)):
            node.meta["val"] = value
        self.assertFalse(_fuse_weight_gradient(graph, sink))
        output.args = (sink,)
        self.assertTrue(_fuse_weight_gradient(graph, sink))
        graph.lint()
        expected = z + x @ y
        result = fx.GraphModule(nn.Module(), graph)(x, y, z)
        self.assertIs(result, z)
        torch.testing.assert_close(z, expected, atol=0, rtol=0)

    def test_linear_backward_fuses_only_the_weight_output(self) -> None:
        """Replace dy.T @ x and leave the original input-gradient consumer and mask intact for dX."""
        graph = fx.Graph()
        dy, x, wt, buffer = (graph.placeholder(n) for n in ("dy", "x", "wt", "buffer"))
        backward = graph.call_function(torch.ops.aten.matmul_backward.default, (dy, x, wt, [True, True]))
        dx = graph.call_function(operator.getitem, (backward, 0))
        dwt = graph.call_function(operator.getitem, (backward, 1))
        grad = graph.call_function(torch.ops.aten.t.default, (dwt,))
        sink = graph.call_function(torch.ops.aten.add_.Tensor, (buffer, grad))
        graph.output((dx, sink))
        for node, shape in ((dy, (2, 5, 3)), (x, (2, 5, 7)), (grad, (3, 7))):
            node.meta["val"] = torch.empty(shape)
        self.assertTrue(_fuse_weight_gradient(graph, sink))
        graph.lint()
        self.assertEqual(list(backward.args[-1]), [True, False])
        self.assertEqual(list(backward.users), [dx])
        self.assertEqual(sink.target, torch.ops.aten.addmm_.default)
        self.assertIs(sink.args[0], buffer)
        self.assertEqual(sink.args[1].target, torch.ops.aten.t.default)
        for op, source in ((sink.args[1].args[0], dy), (sink.args[2], x)):
            self.assertEqual(op.target, torch.ops.aten.flatten.using_ints)
            self.assertEqual(op.args, (source, 0, -2))

    def test_delayed_fp32_promotes_before_addition(self) -> None:
        """At K=2, store only the original BF16 contribution and widen both operands at the addition."""
        plan = GradientSchedule.__new__(GradientSchedule)
        plan.dtype = torch.float32
        graph = fx.Graph()
        lhs, rhs = graph.placeholder("lhs"), graph.placeholder("rhs")
        partial = plan._accumulate(graph, lhs, None, promote=True, owned=False)
        total = plan._accumulate(graph, rhs, partial, promote=True, owned=False)
        graph.output((partial, total))
        graph.lint()
        a, b = torch.tensor([256.], dtype=torch.bfloat16), torch.tensor([1.], dtype=torch.bfloat16)
        first, final = fx.GraphModule(nn.Module(), graph)(a, b)
        self.assertEqual(first.dtype, torch.bfloat16)
        self.assertNotEqual(first.data_ptr(), a.data_ptr())
        self.assertEqual(final.dtype, torch.float32)
        self.assertEqual(final.item(), 257.)

    def test_capture_region_limit_is_shared_by_microbatch_graphs(self) -> None:
        """One native capture in the first graph exhausts a schedule-wide budget of one."""
        plan = GradientSchedule.__new__(GradientSchedule)
        plan.config = PassConfig(aclgraph_mode="dynamic", aclgraph_max_capture_regions=1)
        first, last = _linear_joint_graph(), _linear_joint_graph()
        first.meta["aclgraph_partition_stats"] = {"capture_regions": 1}
        plan.graphs = {"first": first}
        with patch("hyper_parallel.compile.gradient_accumulation.ACLGraphPass.run") as capture:
            self.assertIs(plan._prepare(last), last)
            capture.assert_not_called()

    def test_capture_uses_remaining_budget_and_fake_step_state(self) -> None:
        """Pass fake gradient buffers into the next capture and release the cached graphs on close."""
        plan = GradientSchedule.__new__(GradientSchedule)
        plan.config = PassConfig(aclgraph_mode="dynamic", aclgraph_max_capture_regions=3)
        first, last = _linear_joint_graph(), _linear_joint_graph()
        first.meta["aclgraph_partition_stats"] = {"capture_regions": 1}
        plan.graphs = {"first": first}
        plan.module, plan.model = first, None
        mode = FakeTensorMode()
        plan.examples = (mode.from_tensor(torch.ones(4)),)
        grad = torch.ones(4, 4, dtype=torch.bfloat16)
        plan._state = {0: grad}
        with patch("hyper_parallel.compile.gradient_accumulation.ACLGraphPass.run", return_value=last) as capture:
            plan.graphs["last"] = plan._prepare(last)
        self.assertEqual(capture.call_args.args[1].aclgraph_max_capture_regions, 2)
        fake = capture.call_args.kwargs["example_inputs"][-1][0]
        self.assertIs(fake.fake_mode, mode)
        self.assertEqual((fake.shape, fake.dtype), (grad.shape, grad.dtype))
        self.assertIs(plan._state[0], grad)
        with patch("hyper_parallel.compile.gradient_accumulation.teardown_aclgraph") as teardown:
            plan.close()
        self.assertEqual(teardown.call_args_list, [call(first), call(last)])
        self.assertFalse(plan._state)
        self.assertFalse(plan.graphs)

    def test_invalid_accumulation_policies(self) -> None:
        """Reject mismatched FSDP boundaries and incompatible fusion or dtype requests."""
        for options in (
            {"fuse_wgrad_accumulation": "auto"},
            {"fuse_wgrad_accumulation": True},
            {"accumulation_dtype": "float64"},
            {"aclgraph_max_tensor_mib": -1},
            {"aclgraph_max_tensor_mib": True},
            {"unknown": True},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                PassConfig(gradient_accumulation=options)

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
