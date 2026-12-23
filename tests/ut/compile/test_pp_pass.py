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
"""Unit tests for ``hyper_parallel.compile.passes.parallel.pp_pass.PpPass``.

Covers the pipeline-parallel graph-split contract on hand-built joint
graphs (same style as ``test_fsdp_pass`` — no real tracing, no real
communication):

``run`` guards:
1. Early-returns when distributed is not initialized or ``world_size == 1``.
2. Raises ``ValueError`` when the caller omits the live ``model=`` kwarg.
3. Rejects PP+FSDP without a pp group; with a registered ``pp`` group it
   resolves stage/degree from the group and validates the pp x DP topology.

Stage split (2-stage mini LLM, manual plan):
4. Stage 0: state/grads sliced to its params, fwd subgraph ends at the
   boundary activation, live model prunes foreign submodules, schedule
   stub installed with ``call_module``.
5. Stage 1: symmetric — ``pp_act_in_0`` placeholder, trailing boundary grad
   in bwd outputs, opposite submodules pruned.
6. Boundary values: extra crossing tensors ship as additional boundary
   values (multi-value cuts are supported).

Auto split:
7. ``_auto_stage_split``: even fallback split, layer-container split with
   input/output-side weighting, too-few-children error.

Schedule driver (mocked subgraphs + mocked dist):
9. ``ScheduleGPipe.forward`` microbatch loop: grad averaging, async send
   bookkeeping, receive buffers sized from recv_spec.

1F1B schedule:
14. ``Schedule1F1B``'s real warmup/steady/cooldown loop runs three stages
    concurrently (threaded FIFO P2P shim) and its grads match the non-PP
    full-batch mean; ``num_microbatches < pp_degree`` is rejected.
15. ``PpPass`` dispatches ``PassConfig.pp_schedule`` to the right schedule
    class; the registry stays consistent with ``PP_SCHEDULES`` and rejects
    unknown names.
16. 1F1B frees each microbatch's saved activations as soon as its backward
   consumed them (the last stage keeps only the per-microbatch loss) and
   drains its boundary send buffers one turn later (only the final
   microbatch's sends wait for step end); ``num_microbatches ==
   pp_degree`` stays correct.
17. VPP (`pp_chunks > 1`): rank `r` owns virtual stages `r, r + pp_degree,
   ...`; interleaved-1F1B warmup/steady/cooldown grads match the non-PP
   full-batch mean, including the last-stage -> rank-0 wrap edge and the
   short-microbatch regime.

Review follow-ups:
10. Skip-stage dataflow (values crossing 2+ cuts) is rejected up front
    with an actionable message instead of a generic slice-copy failure.
11. Partial manual plans warn about modules no stage declares; ancestor
    containers of declared elements do not.
12. ``_propagate_anchor_stages`` pulls transitive bwd chains in one
    reverse-topological pass.
13. User inputs are routed by dataflow to the single stage consuming
    them (kwargs-general); multi-stage consumption is rejected and
    unconsumed inputs ride the last stage with a warning.
"""

# Fixture modules below model only a parameter/module tree (the joint graph
# is hand-built and drives PpPass directly), so they intentionally omit a
# callable ``forward``. The tests also spy on the schedule's private
# per-microbatch helpers to assert activation lifetimes.
# pylint: disable=abstract-method,protected-access

import operator
import queue
import threading
import unittest
import warnings
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch


import torch
from torch import fx, nn

from tests.ut.compile.inductor_stub import install_regional_inductor_stub

# Older supported torch builds (2.6/2.7/2.9) have no regional_inductor; install
# the executable test double so the numeric Inductor check still runs.
install_regional_inductor_stub()

from hyper_parallel.compile.compiler import GraphCompiler  # pylint: disable=C0413
from hyper_parallel.compile.pass_config import PP_SCHEDULES, GradientReduction, PassConfig  # pylint: disable=C0413
from hyper_parallel.compile.passes.inductor_pass import InductorPass  # pylint: disable=C0413
from hyper_parallel.compile.passes.parallel.fsdp_pass import (  # pylint: disable=C0413
    SourceGradientReductionPass,
)
from hyper_parallel.compile.passes.parallel.pp_pass import (  # pylint: disable=C0413
    PpPass,
    _BWD,
    _FWD,
    _auto_stage_split,
    _container_stage_plan,
    _is_fsdp_grad_machinery,
)
from hyper_parallel.compile.passes.parallel.pp_schedule import (  # pylint: disable=C0413
    SCHEDULE_REGISTRY,
    Schedule1F1B,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    get_schedule_class,
)
from hyper_parallel.compile.tracer.graph_tracer import (  # pylint: disable=C0413
    run_traced_graph,
    trace_model_graph,
)
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig  # pylint: disable=C0413

_PP_DIST_PATH = "hyper_parallel.compile.passes.parallel.pp_pass.dist"
_PP_RESOLVE_PG_PATH = (
    "hyper_parallel.compile.passes.parallel.pp_pass._resolve_process_group"
)
_SCHED_DIST_PATH = "hyper_parallel.compile.passes.parallel.pp_schedule.dist"

_STAGE_FQNS = ["embed", "lin0", "lin1", "head"]
_ALL_STATE = [f"{m}.{p}" for m in _STAGE_FQNS for p in ("weight", "bias")]


@contextmanager
def _patch_dist(
    world_size: int = 2, rank: int = 0, initialized: bool = True
) -> Iterator[MagicMock]:
    """Patch ``dist`` inside ``pp_pass`` with a stub returning given values."""
    mock_dist = MagicMock()
    mock_dist.is_initialized.return_value = initialized
    mock_dist.get_world_size.return_value = world_size
    mock_dist.get_rank.return_value = rank
    mock_dist.new_group.return_value = MagicMock()
    with patch(_PP_DIST_PATH, mock_dist):
        yield mock_dist


def _stack(*fqns: str) -> dict:
    """``nn_module_stack`` meta: root first, innermost module last."""
    stack = {"": ("", "torch.nn.Module")}
    for fqn in fqns:
        stack[f"k_{fqn}"] = (fqn, f"mod.{fqn}")
    return stack


def _mini_llm_joint_graph(
    extra_cross: bool = False, metric: bool = False, bad_metric: bool = False
) -> fx.GraphModule:
    """Joint fwd+bwd graph for a 4-module mini LLM (2-stage split target).

    Forward: x -> embed -> lin0 -> lin1 -> head -> loss (all ``[4, 4]``
    matmul/add chains; op semantics are irrelevant — the pass only does
    graph surgery). Backward nodes carry ``autograd_backward`` and the
    forward's module stack. The single crossing values are ``h1`` (fwd,
    stage0 -> stage1) and ``g_h1`` (bwd, stage1 -> stage0). ``metric=True``
    appends one trailing ``loss_dict`` output produced by the last stage;
    ``bad_metric=True`` (with ``metric``) adds a second metric owned by
    stage zero, which graph PP cannot export.
    """
    g = fx.Graph()
    ew, eb = g.placeholder("embed_weight"), g.placeholder("embed_bias")
    l0w, l0b = g.placeholder("lin0_weight"), g.placeholder("lin0_bias")
    l1w, l1b = g.placeholder("lin1_weight"), g.placeholder("lin1_bias")
    hw, hb = g.placeholder("head_weight"), g.placeholder("head_bias")
    x = g.placeholder("x")
    # Label placeholder: required by the (state..., input, label) contract
    # even though nothing consumes it in this mini graph.
    g.placeholder("y")

    seq = [0]

    def fwd(target, args, *modules):  # pylint: disable=C9006,C9007
        node = g.call_function(target, args)
        node.meta["nn_module_stack"] = _stack(*modules)
        node.meta["seq_nr"] = seq[0]
        seq[0] += 1
        return node

    def bwd(target, args, seq_nr, *modules):  # pylint: disable=C9006,C9007
        node = g.call_function(target, args)
        node.meta["autograd_backward"] = True
        node.meta["nn_module_stack"] = _stack(*modules)
        # A bwd node carries the seq_nr of the fwd node it differentiates
        # (the same mapping real autograd tracing produces).
        node.meta["seq_nr"] = seq_nr
        return node

    # ---- forward ----
    h0a = fwd(torch.matmul, (x, ew), "embed")
    seq_embed = h0a.meta["seq_nr"]
    h0 = fwd(torch.add, (h0a, eb), "embed")
    h1a = fwd(torch.matmul, (h0, l0w), "lin0")
    seq_lin0 = h1a.meta["seq_nr"]
    h1 = fwd(torch.add, (h1a, l0b), "lin0")
    h2a = fwd(torch.matmul, (h1, l1w), "lin1")
    seq_lin1 = h2a.meta["seq_nr"]
    h2 = fwd(torch.add, (h2a, l1b), "lin1")
    if extra_cross:
        # Second stage-0 -> stage-1 crossing: ships as a second boundary
        # value (multi-value cuts are supported).
        h2 = fwd(torch.add, (h2, h0), "lin1")
    la = fwd(torch.matmul, (h2, hw), "head")
    seq_head = la.meta["seq_nr"]
    logits = fwd(torch.add, (la, hb), "head")
    loss = g.call_function(torch.sum, (logits,))
    loss.meta["nn_module_stack"] = _stack()
    seq_loss = loss.meta["seq_nr"] = 100

    # ---- backward ----
    g_logits = bwd(torch.ones_like, (logits,), seq_loss)
    g_h2 = bwd(torch.matmul, (g_logits, hw), seq_head, "head")
    g_hw = bwd(torch.matmul, (h2, g_logits), seq_head, "head")
    g_hb = bwd(torch.sum, (g_logits,), seq_head, "head")
    g_h1 = bwd(torch.matmul, (g_h2, l1w), seq_lin1, "lin1")
    g_l1w = bwd(torch.matmul, (h1, g_h2), seq_lin1, "lin1")
    g_l1b = bwd(torch.sum, (g_h2,), seq_lin1, "lin1")
    g_h0 = bwd(torch.matmul, (g_h1, l0w), seq_lin0, "lin0")
    g_l0w = bwd(torch.matmul, (h0, g_h1), seq_lin0, "lin0")
    g_l0b = bwd(torch.sum, (g_h1,), seq_lin0, "lin0")
    g_ew = bwd(torch.matmul, (x, g_h0), seq_embed, "embed")
    g_eb = bwd(torch.sum, (g_h0,), seq_embed, "embed")
    h1.meta["val"] = torch.empty(4, 4)
    g_h1.meta["val"] = torch.empty(4, 4)
    if extra_cross:
        h0.meta["val"] = torch.empty(4, 4)

    outputs = [loss, g_ew, g_eb, g_l0w, g_l0b, g_l1w, g_l1b, g_hw, g_hb]
    if metric:
        # A traced ``loss_dict`` value: a forward node of the last stage,
        # emitted after the gradients.
        metric_node = fwd(torch.sum, (logits,), "head")
        metric_node.meta["val"] = torch.empty(())
        outputs.append(metric_node)
    if bad_metric:
        # A second metric owned by stage zero: not exportable from the last
        # stage's forward outputs.
        bad_metric_node = fwd(torch.sum, (h0,), "embed")
        bad_metric_node.meta["val"] = torch.empty(())
        outputs.append(bad_metric_node)
    g.output(outputs)
    # Real traced graphs carry FakeTensor 'val' meta on every node; the
    # pass sizes P2P receive buffers from it. Mirror that here.
    for node in g.nodes:
        if node.op not in ("placeholder", "output") and "val" not in node.meta:
            node.meta["val"] = torch.empty(4, 4)
    gm = fx.GraphModule({}, g)
    gm.state_fqns = list(_ALL_STATE)
    gm.state_is_param = [True] * len(_ALL_STATE)
    gm.num_state_inputs = len(_ALL_STATE)
    if metric:
        gm.loss_dict_keys = ["foundation_loss"]
    if bad_metric:
        gm.loss_dict_keys = ["foundation_loss", "embed_metric"]
    return gm


class MiniLLM(nn.Module):
    """Live model matching ``_mini_llm_joint_graph`` (no layer container)."""

    def __init__(self) -> None:
        """Initialize four leaf linears: embed, lin0, lin1, head."""
        super().__init__()
        self.embed = nn.Linear(4, 4)
        self.lin0 = nn.Linear(4, 4)
        self.lin1 = nn.Linear(4, 4)
        self.head = nn.Linear(4, 4)


class TinyLM(nn.Module):
    """Live model matching ``_tiny_lm_joint_graph``'s module layout."""

    def __init__(self) -> None:
        """Initialize embed/lin0/lin1/head."""
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.lin0 = nn.Linear(8, 8)
        self.lin1 = nn.Linear(8, 8)
        self.head = nn.Linear(8, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return vocab logits for ``x``."""
        h = self.embed(x)
        h = torch.relu(self.lin0(h))
        return self.head(self.lin1(h))


class TinyGatedLM(nn.Module):
    """Live model for the 3-input routing tests (embed/gate/lin0|lin1/head)."""

    def __init__(self) -> None:
        """Initialize embed, gate, lin0 (stage 0) and lin1, head (stage 1)."""
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.gate = nn.Linear(8, 8)
        self.lin0 = nn.Linear(8, 8)
        self.lin1 = nn.Linear(8, 8)
        self.head = nn.Linear(8, 16)

    def forward(self, x: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        """Gate the embeddings with ``aux`` and return vocab logits."""
        h = self.embed(x)
        h = h * torch.sigmoid(self.gate(aux))
        h = torch.relu(self.lin0(h))
        return self.head(self.lin1(h))


class ContainerModel(nn.Module):
    """LLM-shaped model: input module, layer container, output modules."""

    def __init__(self, num_layers: int = 5) -> None:
        """Initialize embedding, a ModuleList layer container, head."""
        super().__init__()
        self.tok_embeddings = nn.Linear(4, 4)
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(num_layers)])
        self.norm = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 4)


class ThreeModule(nn.Module):
    """Three leaf modules for the 3-stage skip-dataflow test."""

    def __init__(self) -> None:
        """Initialize m0/m1/m2 leaves."""
        super().__init__()
        self.m0 = nn.Linear(4, 4)
        self.m1 = nn.Linear(4, 4)
        self.m2 = nn.Linear(4, 4)


def _skip_stage_joint_graph() -> fx.GraphModule:
    """3-stage forward graph whose stage-2 add consumes stage 0's output.

    ``a`` (stage 0) feeds both ``b`` (stage 1) and the residual add on
    stage 2 — a skip connection spanning two cuts that v1 cannot ship.
    """
    g = fx.Graph()
    m0w = g.placeholder("m0_weight")
    m1w = g.placeholder("m1_weight")
    g.placeholder("m2_weight")
    x = g.placeholder("x")
    g.placeholder("y")

    def fwd(target, args, module):  # pylint: disable=C9006,C9007
        node = g.call_function(target, args)
        node.meta["nn_module_stack"] = _stack(module)
        node.meta["val"] = torch.empty(4, 4)
        return node

    a = fwd(torch.matmul, (x, m0w), "m0")
    b = fwd(torch.matmul, (a, m1w), "m1")
    c = fwd(torch.add, (b, a), "m2")
    loss = g.call_function(torch.sum, (c,))
    loss.meta["nn_module_stack"] = _stack()
    loss.meta["val"] = torch.empty(())
    g.output([loss])
    gm = fx.GraphModule({}, g)
    gm.state_fqns = ["m0.weight", "m1.weight", "m2.weight"]
    gm.state_is_param = [True] * 3
    gm.num_state_inputs = 3
    return gm


def _run_pp(gm, model, rank, cfg=None):
    cfg = cfg or PassConfig(
        fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
    )
    pas = PpPass()
    with _patch_dist(world_size=2, rank=rank):
        return pas.run(gm, cfg, model=model), gm, model, pas


def _build_pp_stages(
    jg_factory: Callable[[], fx.GraphModule],
    model_factory: Callable[[], nn.Module],
    cfg: PassConfig,
    pp_degree: int = 2,
    pass_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[int, nn.Module], Dict[int, Any]]:
    """Run ``PpPass`` as every rank; return ``({rank: model}, {rank: schedule})``.

    Each rank gets its own freshly traced graph/model (mutated in place).
    """
    models: Dict[int, nn.Module] = {}
    scheds: Dict[int, Any] = {}
    for rank in range(pp_degree):
        jg = jg_factory()
        model = model_factory()
        with _patch_dist(world_size=pp_degree, rank=rank):
            PpPass().run(
                jg.graph_module, cfg, model=model, **(pass_kwargs or {})
            )
        # Terminal backend compilation runs AFTER PpPass and compiles the
        # schedule's per-stage subgraphs (cfg.inductor_mode == "off" is a
        # no-op). Keep it inside the loop so each rank's schedule is compiled.
        InductorPass().run(jg.graph_module, cfg)
        models[rank] = model
        scheds[rank] = jg.graph_module.pp_schedule
    return models, scheds


def _stage_grads_by_fqn(
    model: nn.Module, grads: Sequence[torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Map a stage's parameter-gradient list to FQNs via the model's own order."""
    fqns = [name for name, p in model.named_parameters() if p.requires_grad]
    return dict(zip(fqns, grads))


def _reference_grads_by_fqn(
    joint_graph: fx.GraphModule, model: nn.Module, train_inputs: Dict[str, Any]
) -> Dict[str, torch.Tensor]:
    """Full-batch non-PP reference: run the plain joint graph, return grads by FQN."""
    _, grads, _ = run_traced_graph(joint_graph, model, train_inputs)
    return {name: g.clone() for name, g in _stage_grads_by_fqn(model, grads).items()}


def _assert_grads_match(
    case: unittest.TestCase,
    actual_by_fqn: Dict[str, torch.Tensor],
    expected_by_fqn: Dict[str, torch.Tensor],
) -> None:
    """Assert PP grads cover every reference FQN and match within tolerance."""
    case.assertEqual(set(actual_by_fqn), set(expected_by_fqn), "missing FQN")
    for name, ref_grad in expected_by_fqn.items():
        case.assertTrue(
            torch.allclose(actual_by_fqn[name], ref_grad, atol=1e-6, rtol=1e-5),
            f"PP grad for {name}={actual_by_fqn[name]} != reference {ref_grad}",
        )


class TestPpPassRunGuards(unittest.TestCase):
    """``PpPass.run`` early-returns / raises on bad preconditions."""

    def test_run_skips_when_dist_not_initialized(self):
        """Test the pass early-returns when ``dist`` is not initialized."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2)
        gm = _mini_llm_joint_graph()
        model = MiniLLM()
        with _patch_dist(initialized=False):
            result = PpPass().run(gm, cfg, model=model)
        self.assertIs(result, gm, "skipped run should return the same graph")
        self.assertEqual(
            len(gm.state_fqns),
            8,
            "skipped run must not slice state_fqns",
        )

    def test_run_skips_when_world_size_one(self):
        """Test the pass early-returns when ``world_size == 1``."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2)
        gm = _mini_llm_joint_graph()
        with _patch_dist(world_size=1, initialized=True):
            result = PpPass().run(gm, cfg, model=MiniLLM())
        self.assertIs(result, gm, "single-card run should return the same graph")

    def test_run_raises_when_model_kwarg_missing(self):
        """Test the pass raises when the live ``model=`` kwarg is omitted."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2)
        gm = _mini_llm_joint_graph()
        with _patch_dist(world_size=2, rank=0):
            with self.assertRaises(ValueError) as ctx:
                PpPass().run(gm, cfg)
        self.assertIn("model", str(ctx.exception))

    def test_run_forwards_projected_split_points_to_stage_plan(self):
        """``run`` threads ``PassConfig.pp_split_points`` into the stage plan."""
        cfg = PassConfig(
            fsdp_enabled=False,
            pp_enabled=True,
            pp_degree=2,
            pp_microbatch_size=1,
            pp_split_points=[2],
        )
        gm = _mini_llm_joint_graph()
        model = MiniLLM()
        captured = {}
        original = PpPass._resolve_stage_plan

        def spy(self, model, num_stages, split_points=None):
            captured["split_points"] = split_points
            return original(self, model, num_stages)

        with _patch_dist(world_size=2, rank=0):
            with patch.object(PpPass, "_resolve_stage_plan", spy):
                PpPass().run(gm, cfg, model=model)
        self.assertEqual(captured["split_points"], [2])

    def test_run_rejects_fsdp_hybrid_without_mesh(self):
        """Test PP+FSDP without a mesh is rejected (1-D fallback can't host PP)."""
        cfg = PassConfig(fsdp_enabled=True, pp_enabled=True, pp_degree=2)
        gm = _mini_llm_joint_graph()
        with _patch_dist(world_size=2, rank=0):
            with self.assertRaises(ValueError) as ctx:
                PpPass().run(gm, cfg, model=MiniLLM())
        self.assertIn("mesh", str(ctx.exception))

    def test_run_rejects_partial_pp_degree(self):
        """Test 1 < pp_degree < world_size is rejected (no silent DP replication).

        Multiple ranks would map onto one stage while the group is the whole
        world, funneling every replica's P2P into a single peer rank.
        """
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2)
        gm = _mini_llm_joint_graph()
        with _patch_dist(world_size=4, rank=0):
            with self.assertRaises(ValueError) as ctx:
                PpPass().run(gm, cfg, model=MiniLLM())
        self.assertIn("pure-PP", str(ctx.exception))

    def test_run_skips_when_pp_degree_one(self):
        """Test ``pp_degree=1`` explicitly disables the pass."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=1)
        gm = _mini_llm_joint_graph()
        with _patch_dist(world_size=3, rank=0):
            result = PpPass().run(gm, cfg, model=MiniLLM())
        self.assertIs(result, gm, "pp_degree=1 run should return the same graph")
        self.assertEqual(len(gm.state_fqns), 8, "skipped run must not slice state_fqns")


class TestPpPassFsdpHybrid(unittest.TestCase):
    """PP+DP hybrid: resolve stage/degree from the registered pp group."""

    STAGE1_STATE = ["lin1.weight", "lin1.bias", "head.weight", "head.bias"]

    @staticmethod
    def _hybrid_cfg(**overrides: Any) -> PassConfig:
        """Hybrid config: 2 pp stages x 2 DP ranks over a 4-rank world."""
        cfg = {
            "fsdp_enabled": True,
            "pp_enabled": True,
            "pp_degree": 2,
            "fsdp_degree": 2,
            "pp_microbatch_size": 1,
        }
        cfg.update(overrides)
        return PassConfig(**cfg)

    @contextmanager
    def _hybrid_dist(self, group_rank: int):
        """Group queries see the 2-rank pp axis; the world sees 4 ranks."""
        with _patch_dist(world_size=4, rank=2 * group_rank) as mock_dist:
            mock_dist.get_world_size.side_effect = lambda group=None: (
                2 if group is not None else 4
            )
            mock_dist.get_rank.side_effect = lambda group=None: (
                group_rank if group is not None else 2 * group_rank
            )
            with patch(_PP_RESOLVE_PG_PATH, return_value=MagicMock()) as resolve:
                yield mock_dist, resolve

    def _run(self, gm, model, group_rank=0, cfg=None, from_context=False):
        """Run ``PpPass`` as pp group rank ``group_rank``; return dist + group."""
        cfg = cfg or self._hybrid_cfg()
        with self._hybrid_dist(group_rank) as (mock_dist, resolve):
            PpPass().run(
                gm,
                cfg,
                model=model,
                pp_group_name="pp",
                pp_from_context=from_context,
            )
        return mock_dist, resolve.return_value

    def test_stage_resolved_from_pp_group_rank(self):
        """Stage index and slicing follow the pp group rank, not the world rank."""
        for group_rank, expected in (
            (0, ["embed.weight", "embed.bias", "lin0.weight", "lin0.bias"]),
            (1, self.STAGE1_STATE),
        ):
            with self.subTest(group_rank=group_rank):
                gm = _mini_llm_joint_graph()
                _, pg = self._run(gm, MiniLLM(), group_rank)
                self.assertEqual(gm.state_fqns, expected)
                self.assertEqual(gm.pp_schedule.stage_idx, group_rank)
                self.assertEqual(gm.pp_schedule.pp_degree, 2)
                self.assertIs(gm.pp_schedule.pp_group, pg)

    def test_derives_fsdp_degree_without_new_group(self):
        """Unset ``fsdp_degree`` is derived; no world-sized group is built."""
        gm = _mini_llm_joint_graph()
        mock_dist, _ = self._run(
            gm, MiniLLM(), group_rank=1, cfg=self._hybrid_cfg(fsdp_degree=None)
        )
        mock_dist.new_group.assert_not_called()
        self.assertEqual(gm.pp_schedule.stage_idx, 1)

    def test_rejects_invalid_topology(self):
        """Rejects untiled degrees, a pp-degree mismatch, and HSDP."""
        cases = (
            ({"fsdp_degree": 3}, "tile the world"),
            ({"pp_degree": 4, "fsdp_degree": 1}, "does not match"),
            ({"dp_mode": "hsdp"}, "3-D"),
        )
        for overrides, match in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, match):
                    self._run(
                        _mini_llm_joint_graph(),
                        MiniLLM(),
                        cfg=self._hybrid_cfg(**overrides),
                    )

    def test_context_topology_allows_hsdp_and_untiled_degrees(self):
        """A MeshContext-derived pp group trusts the already-validated topology.

        The eager ``MeshContext.build_meshs`` validates the full
        ``(pp, dp, cp, tp)`` topology, so ``PpPass`` must neither reject HSDP
        nor require ``pp_degree * dp_degree == world_size`` for this path.
        """
        for overrides in ({"dp_mode": "hsdp"}, {"fsdp_degree": 3}):
            with self.subTest(overrides=overrides):
                gm = _mini_llm_joint_graph()
                self._run(
                    gm,
                    MiniLLM(),
                    group_rank=1,
                    cfg=self._hybrid_cfg(**overrides),
                    from_context=True,
                )
                self.assertEqual(gm.pp_schedule.stage_idx, 1)
                self.assertEqual(gm.pp_schedule.pp_degree, 2)


class TestRecomputeStageBoundaries(unittest.TestCase):
    """Keep routed recompute local and replay downstream forward values during backward."""

    def test_topk_backward_zeros_follow_scatter(self) -> None:
        """Place input-free gradient buffers with their scatter on each virtual stage."""
        graph = fx.Graph()
        indices = [graph.placeholder(f"indices_{stage}") for stage in range(4)]
        grads = [graph.placeholder(f"grad_{stage}") for stage in range(4)]
        stages = {node: stage for inputs in (indices, grads) for stage, node in enumerate(inputs)}
        phases = {node: "fwd" for node in stages}
        buffers = {}
        outputs = []
        for stage in reversed(range(4)):
            zeros = graph.call_function(torch.ops.aten.zeros.default, ([8, 4],))
            scatter = graph.call_function(torch.ops.aten.scatter.src, (zeros, -1, indices[stage], grads[stage]))
            phases[zeros] = phases[scatter] = "bwd"
            buffers[zeros] = stage
            outputs.append(scatter)
        graph.output(tuple(outputs))

        PpPass()._classify_backward_nodes(graph, set(), 4, stages, phases, {})

        for node, expected in buffers.items():
            self.assertEqual(stages[node], expected, f"{node} stage {stages[node]} != {expected}")
        PpPass._validate_adjacent_dataflow(fx.GraphModule(nn.Module(), graph), stages, phases)

    def test_recompute_follows_forward_owner(self) -> None:
        """An upstream activation must not pull a downstream replay to stage zero."""
        graph = fx.Graph()
        activation = graph.placeholder("activation")
        route = graph.call_function(torch.relu, (activation,))
        replay = graph.call_function(torch.relu, (activation,))
        replay.meta["ac_recomputed_from"] = route.name
        stages = {activation: 0, route: 1}
        phases = {activation: _FWD, route: _FWD, replay: _BWD}
        PpPass()._classify_backward_nodes(graph, set(), 2, stages, phases, {})
        self.assertEqual(stages[replay], 1)

    def test_erased_recompute_prefers_module_owner(self) -> None:
        """A replay retains its module's stage even with only upstream inputs."""
        graph = fx.Graph()
        early = graph.placeholder("early")
        replay = graph.call_function(torch.relu, (early,))
        replay.meta.update(ac_recomputed_from="erased_relu", nn_module_stack=_stack("layers.2"))
        stages = {early: 0}
        phases = {early: _FWD, replay: _BWD}
        PpPass()._classify_backward_nodes(graph, set(), 2, stages, phases, {"layers.2": 1})
        self.assertEqual(stages[replay], 1)

    def test_erased_recompute_uses_forward_input_stages(self) -> None:
        """An erased forward join belongs to the latest input, unlike a backward join."""
        graph = fx.Graph()
        early = graph.placeholder("early")
        late = graph.placeholder("late")
        replay = graph.call_function(torch.add, (early, late))
        replay.meta["ac_recomputed_from"] = "erased_join"
        backward = graph.call_function(torch.add, (early, late))
        stages = {early: 0, late: 1}
        phases = {early: _FWD, late: _FWD, replay: _BWD, backward: _BWD}
        PpPass()._classify_backward_nodes(graph, set(), 2, stages, phases, {})
        self.assertEqual(stages[replay], 1)
        self.assertEqual(stages[backward], 0)

    def test_forward_values_return_via_backward(self) -> None:
        """A downstream tensor and split length travel upstream only during backward."""
        for rank in (0, 1):
            with self.subTest(rank=rank):
                gm = _mini_llm_joint_graph()
                outputs = next(node for node in gm.graph.nodes if node.op == "output").args[0]
                loss, weight_grad = outputs[0], outputs[3]
                with gm.graph.inserting_before(loss):
                    route = gm.graph.call_function(torch.cumsum, (loss.args[0], 0))
                    route.meta["val"] = torch.empty(4, 4)
                    length = gm.graph.call_function(torch.ops.aten.sym_size.int, (route, 0))
                    length.meta["val"] = 4
                with gm.graph.inserting_before(weight_grad):
                    scaled = gm.graph.call_function(torch.add, (weight_grad.args[0], route), {"alpha": length})
                    scaled.meta["autograd_backward"] = True
                weight_grad.args = (scaled, weight_grad.args[1])
                result, *_ = _run_pp(gm, MiniLLM(), rank)
                schedule = result.pp_schedule
                nodes = list(schedule.bwd_gm.graph.nodes)
                if rank == 0:
                    scaled = next(node for node in nodes if node.target == torch.add)
                    self.assertEqual(scaled.args[1].name, "pp_grad_in_0")
                    self.assertEqual(scaled.kwargs["alpha"].name, "pp_grad_in_1")
                else:
                    sent = nodes[-1].args[0][schedule.num_trainable:]
                    self.assertEqual([arg.name for arg in sent[:2]], [f"pp_fwd_{route.name}", f"pp_fwd_{length.name}"])


class TestPpPassStage0(unittest.TestCase):
    """Stage 0 split: slicing, pruning, schedule stub."""

    def setUp(self) -> None:
        """Run the pass as rank 0 against a fresh mini-LLM graph."""
        self.gm = _mini_llm_joint_graph()
        self.model = MiniLLM()
        _run_pp(self.gm, self.model, rank=0)

    def test_state_sliced_to_stage0(self):
        """Test ``state_fqns`` is updated IN PLACE to stage 0's params."""
        self.assertEqual(
            self.gm.state_fqns,
            ["embed.weight", "embed.bias", "lin0.weight", "lin0.bias"],
            f"stage 0 owns embed+lin0 state, got {self.gm.state_fqns}",
        )
        self.assertEqual(self.gm.num_state_inputs, 4)

    def test_foreign_submodules_pruned(self):
        """Test lin1/head are pruned from the live model, stage modules kept."""
        self.assertIsNone(self.model.lin1, "foreign stage-1 module must be pruned")
        self.assertIsNone(self.model.head, "foreign stage-1 module must be pruned")
        self.assertIsNotNone(self.model.embed, "stage-0 module must survive")
        self.assertIsNotNone(self.model.lin0, "stage-0 module must survive")

    def test_schedule_stub_installed(self):
        """Test the stub graph dispatches via a call_module node."""
        sched = self.gm.pp_schedule
        self.assertIsInstance(sched, ScheduleGPipe)
        self.assertEqual(sched.stage_idx, 0)
        self.assertEqual(sched.num_state, 4)
        self.assertEqual(sched.num_trainable, 4)
        module_calls = [n for n in self.gm.graph.nodes if n.op == "call_module"]
        self.assertEqual(
            len(module_calls),
            1,
            f"stub must have exactly one call_module, got {module_calls}",
        )
        self.assertEqual(module_calls[0].target, "pp_schedule")

    def test_fwd_subgraph_ends_at_boundary(self):
        """Test the fwd subgraph computes stage-0 modules and emits h1 first."""
        fwd_g = self.gm.pp_schedule.fwd_gm.graph
        out = next(n for n in fwd_g.nodes if n.op == "output")
        self.assertEqual(
            out.args[0][0].target,
            torch.add,
            "first fwd output must be the boundary activation (h1 = add)",
        )
        # 4 outputs: h1 + saved (lin0.weight round-trip, h0, x)
        self.assertEqual(len(out.args[0]), 4)
        # No stage-1 ops leaked in: lin1's matmul would reference l1w which
        # is not a stage-0 placeholder.
        placeholder_names = [n.name for n in fwd_g.nodes if n.op == "placeholder"]
        self.assertNotIn("lin1_weight", placeholder_names)

    def test_bwd_subgraph_outputs_only_stage_grads(self):
        """Test bwd outputs are exactly stage 0's 4 param grads (no trailing)."""
        bwd_g = self.gm.pp_schedule.bwd_gm.graph
        out = next(n for n in bwd_g.nodes if n.op == "output")
        self.assertEqual(
            len(out.args[0]),
            4,
            f"stage 0 has 4 trainable params, got {len(out.args[0])} outputs",
        )


class TestPpPassStage1(unittest.TestCase):
    """Stage 1 split: recv placeholder, trailing boundary grad, pruning."""

    def setUp(self) -> None:
        """Run the pass as rank 1 against a fresh mini-LLM graph."""
        self.gm = _mini_llm_joint_graph()
        self.model = MiniLLM()
        _run_pp(self.gm, self.model, rank=1)

    def test_state_sliced_to_stage1(self):
        """Test ``state_fqns`` is updated IN PLACE to stage 1's params."""
        self.assertEqual(
            self.gm.state_fqns,
            ["lin1.weight", "lin1.bias", "head.weight", "head.bias"],
            f"stage 1 owns lin1+head state, got {self.gm.state_fqns}",
        )

    def test_foreign_submodules_pruned(self):
        """Test embed/lin0 are pruned, stage-1 modules kept."""
        self.assertIsNone(self.model.embed)
        self.assertIsNone(self.model.lin0)
        self.assertIsNotNone(self.model.lin1)
        self.assertIsNotNone(self.model.head)

    def test_fwd_takes_act_in_placeholder(self):
        """Test the fwd subgraph receives the boundary activation."""
        sched = self.gm.pp_schedule
        self.assertEqual(sched.stage_idx, 1)
        self.assertEqual(
            sched.recv_spec,
            [("tensor", (4, 4), torch.float32, torch.device("cpu"))],
            "stage 1 needs recv-buffer metadata for the boundary activation",
        )
        fwd_g = sched.fwd_gm.graph
        ph_names = [n.name for n in fwd_g.nodes if n.op == "placeholder"]
        self.assertIn("pp_act_in_0", ph_names)
        out = next(n for n in fwd_g.nodes if n.op == "output")
        self.assertEqual(
            out.args[0][0].target,
            torch.sum,
            "first fwd output on the last stage must be the loss",
        )

    def test_bwd_emits_trailing_boundary_grad(self):
        """Test bwd outputs carry the boundary gradient for stage 0."""
        sched = self.gm.pp_schedule
        bwd_g = sched.bwd_gm.graph
        out = next(n for n in bwd_g.nodes if n.op == "output")
        self.assertEqual(
            len(out.args[0]),
            5,
            "4 param grads + 1 trailing boundary gradient",
        )
        ph_names = [n.name for n in bwd_g.nodes if n.op == "placeholder"]
        # Stage 1 is the last stage: its single gradient slot is the
        # ones_like(loss) placeholder instead of a received gradient.
        self.assertIn("pp_grad_ones", ph_names)


class TestPpPassErrors(unittest.TestCase):
    """Boundary and plan validation errors."""

    def test_multiple_crossing_tensors_supported(self):
        """Test extra crossing values ship as additional boundary outputs."""
        gm = _mini_llm_joint_graph(extra_cross=True)
        _run_pp(gm, MiniLLM(), rank=0)
        sched = gm.pp_schedule
        # Stage 0 now ships h1 AND h0 (2 fwd boundary values).
        self.assertEqual(sched.num_send, 2)
        fwd_g = sched.fwd_gm.graph
        out = next(n for n in fwd_g.nodes if n.op == "output")
        self.assertEqual(
            len(out.args[0]),
            4,
            "2 crossing values (h1, h0) + 2 saved (lin0.weight, x) — h0 "
            "crosses so it is deduplicated out of saved",
        )

    def test_skip_stage_dataflow_rejected(self):
        """Test a value crossing 2+ cuts fails with an actionable error.

        ``a`` is produced on stage 0 and consumed by stage 2's residual
        add — v1 has no route for it (only neighbouring stages exchange
        boundary values), so the pass must reject it up front instead of
        failing later inside the slice copy with a generic message.
        """
        gm = _skip_stage_joint_graph()
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=3)
        with _patch_dist(world_size=3, rank=2):
            with self.assertRaises(ValueError) as ctx:
                PpPass().run(gm, cfg, model=ThreeModule())
        self.assertIn("neighbouring stages", str(ctx.exception))
        self.assertIn("stage 0", str(ctx.exception))
        self.assertIn("stage 2", str(ctx.exception))

    def test_reverse_forward_flow_rejected(self):
        """A forward value consumed on an earlier stage is rejected.

        A decoder-loop-shared module (e.g. ``rotary_emb``) pinned to a later
        stage produces this shape: the value is made on the last stage but
        consumed by layer 0 on the first stage. The forward pass only ships
        activations toward higher stages, so this must fail up front — even
        when the two stages are adjacent (``abs == 1``), which the skip-stage
        check alone does not catch.
        """
        graph = fx.Graph()
        shared = graph.placeholder("shared")
        layer0 = graph.call_function(torch.add, (shared, shared))
        loss = graph.call_function(torch.sum, (layer0,))
        graph.output([loss])
        gm = fx.GraphModule({}, graph)
        node_phase = {shared: _FWD, layer0: _FWD, loss: _FWD}
        # Adjacent reverse (abs == 1) is the previously-missed case.
        with self.assertRaisesRegex(ValueError, "earlier stage"):
            PpPass._validate_adjacent_dataflow(  # pylint: disable=protected-access
                gm, {shared: 1, layer0: 0, loss: 0}, node_phase
            )
        # Non-adjacent reverse still trips the skip-stage check.
        with self.assertRaisesRegex(ValueError, "neighbouring stages"):
            PpPass._validate_adjacent_dataflow(  # pylint: disable=protected-access
                gm, {shared: 3, layer0: 0, loss: 0}, node_phase
            )

    def test_reverse_backward_flow_allowed(self):
        """Backward gradients legitimately flow from a later stage to an earlier one."""
        graph = fx.Graph()
        shared = graph.placeholder("shared")
        layer0 = graph.call_function(torch.add, (shared, shared))
        loss = graph.call_function(torch.sum, (layer0,))
        graph.output([loss])
        gm = fx.GraphModule({}, graph)
        node_phase = {shared: _BWD, layer0: _BWD, loss: _BWD}
        PpPass._validate_adjacent_dataflow(  # pylint: disable=protected-access
            gm, {shared: 1, layer0: 0, loss: 0}, node_phase
        )

    def test_replicated_user_input_spans_non_adjacent_stages(self):
        """A user input consumed on stages 0 and 2 is replicated, not shipped.

        ``_route_user_inputs`` pins a multi-consumer input to its first stage
        and hands every rank the full input list, so the adjacent-dataflow
        check must not treat its non-adjacent consumers as a skip connection.
        A state placeholder with the same stages must still be rejected.
        """
        graph = fx.Graph()
        shared = graph.placeholder("shared")
        consumer0 = graph.call_function(torch.add, (shared, shared))
        consumer2 = graph.call_function(torch.mul, (shared, shared))
        graph.output((consumer0, consumer2))
        gm = fx.GraphModule({}, graph)
        node_stage = {shared: 0, consumer0: 0, consumer2: 2}
        node_phase = {
            shared: _FWD,
            consumer0: _FWD,
            consumer2: _FWD,
        }
        PpPass._validate_adjacent_dataflow(  # pylint: disable=protected-access
            gm, node_stage, node_phase, {shared}
        )
        with self.assertRaisesRegex(ValueError, "neighbouring stages"):
            PpPass._validate_adjacent_dataflow(  # pylint: disable=protected-access
                gm, node_stage, node_phase
            )


class TestPruneLiveModel(unittest.TestCase):
    """``_prune_live_model`` handles container elements with descendant cuts."""

    def test_descendant_cut_recurses_into_container_element(self):
        """Test a cut inside a container element recurses (key-preserving).

        A manual plan declaring ``blocks.0.inner`` must keep that descendant,
        prune its non-stage sibling inside the same element, drop the whole
        foreign element WITHOUT reindexing the surviving key, and prune
        foreign modules outside the container.
        """

        class Nested(nn.Module):
            """Element with two leaf children, only one on the stage."""

            def __init__(self) -> None:
                """Initialize ``inner`` and ``extra`` leaves."""
                super().__init__()
                self.inner = nn.Linear(4, 4)
                self.extra = nn.Linear(4, 4)

        class NestedContainer(nn.Module):
            """Layer container of nested elements plus a head."""

            def __init__(self) -> None:
                """Initialize two container elements and a head."""
                super().__init__()
                self.blocks = nn.ModuleList([Nested(), Nested()])
                self.head = nn.Linear(4, 4)

        model = NestedContainer()
        PpPass()._prune_live_model(model, ["blocks.0.inner"])  # pylint: disable=protected-access
        self.assertIsNotNone(
            model.blocks[0].inner, "declared descendant module must survive"
        )
        self.assertIsNone(
            model.blocks[0].extra, "sibling inside the cut element is pruned"
        )
        self.assertIsNone(model.head, "foreign module outside the container is pruned")
        self.assertEqual(
            list(model.blocks._modules.keys()),  # pylint: disable=protected-access
            ["0"],
            "pruned element key is removed without reindexing survivors",
        )


class TestAutoStageSplit(unittest.TestCase):
    """Default even-by-layers split."""

    def test_even_fallback_split_without_container(self):
        """Test top-level children split evenly without a ModuleList."""
        stages = _auto_stage_split(MiniLLM(), 2)
        self.assertEqual(stages, [["embed", "lin0"], ["lin1", "head"]])

    def test_container_split_with_input_output_weighting(self):
        """Test layers are evenly distributed; head/tail modules attached."""
        stages = _auto_stage_split(ContainerModel(num_layers=5), 2)
        self.assertEqual(
            stages,
            [
                ["tok_embeddings", "layers.0", "layers.1", "layers.2"],
                ["layers.3", "layers.4", "norm", "lm_head"],
            ],
        )

    def test_too_few_children_rejected(self):
        """Test more stages than children is an error without a container."""

        class TwoModule(nn.Module):
            """Two top-level leaf modules, no layer container."""

            def __init__(self) -> None:
                """Initialize modules ``a`` and ``b``."""
                super().__init__()
                self.a = nn.Linear(2, 2)
                self.b = nn.Linear(2, 2)

        with self.assertRaises(ValueError):
            _auto_stage_split(TwoModule(), 4)

    def test_single_stage_rejected(self):
        """Test ``pp_degree < 2`` cannot produce a split."""
        with self.assertRaises(ValueError):
            _auto_stage_split(MiniLLM(), 1)


class TestExplicitStagePlan(unittest.TestCase):
    """Explicit eager split points resolved against the adapter container."""

    @staticmethod
    def _nested_model() -> nn.Module:
        """Return an HF-shaped model with a nested ``model.layers`` container."""

        class NestedModel(nn.Module):
            """Nested decoder container plus embedding/head siblings."""

            def __init__(self) -> None:
                """Initialize four layers and endpoint modules."""
                super().__init__()
                self.model = nn.Module()
                self.model.embed = nn.Linear(4, 4)
                self.model.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
                self.model.norm = nn.Linear(4, 4)
                self.lm_head = nn.Linear(4, 4)

        return NestedModel()

    def test_nested_container_split_points(self):
        """Cuts index the nested decoder container; even split matches [2]."""
        expected = [
            ["model.embed", "model.layers.0", "model.layers.1"],
            ["model.layers.2", "model.layers.3", "model.norm", "lm_head"],
        ]
        self.assertEqual(
            _container_stage_plan(self._nested_model(), "model.layers", 2, [2]),
            expected,
        )
        self.assertEqual(
            _container_stage_plan(self._nested_model(), "model.layers", 2),
            expected,
        )

    def test_nested_endpoints_follow_forward_order(self):
        """Shallow-before then deep-before lead; deep-after then shallow-after trail."""

        class DeepModel(nn.Module):
            """Root ``pre`` before ``model`` and root ``lm_head`` after it."""

            def __init__(self) -> None:
                """Build nested decoder plus root endpoints."""
                super().__init__()
                self.pre = nn.Linear(4, 4)
                self.model = nn.Module()
                self.model.embed = nn.Linear(4, 4)
                self.model.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])
                self.model.norm = nn.Linear(4, 4)
                self.lm_head = nn.Linear(4, 4)

        stages = _container_stage_plan(DeepModel(), "model.layers", 2, [2])
        self.assertEqual(
            stages,
            [
                ["pre", "model.embed", "model.layers.0", "model.layers.1"],
                ["model.layers.2", "model.layers.3", "model.norm", "lm_head"],
            ],
        )

    def test_wrong_cut_count_rejected(self):
        """The cut count must equal ``num_stages - 1``."""
        with self.assertRaisesRegex(ValueError, "cuts"):
            _container_stage_plan(self._nested_model(), "model.layers", 2, [1, 2])

    def test_resolve_stage_plan_uses_adapter_container(self):
        """``PpPass`` resolves split points through the model adapter."""
        pas = PpPass()
        with patch(
            "hyper_parallel.compile.passes.parallel.pp_pass."
            "resolve_pipeline_layers_fqn",
            return_value="layers",
        ):
            stages = pas._resolve_stage_plan(  # pylint: disable=protected-access
                ContainerModel(num_layers=4), 2, [2]
            )
        self.assertEqual(
            stages,
            [
                ["tok_embeddings", "layers.0", "layers.1"],
                ["layers.2", "layers.3", "norm", "lm_head"],
            ],
        )

    def test_auto_stage_plan_uses_adapter_container(self):
        """No explicit cuts resolves the adapter container, not top-level children."""
        with patch(
            "hyper_parallel.compile.passes.parallel.pp_pass."
            "resolve_pipeline_layers_fqn",
            return_value="model.layers",
        ):
            stages = PpPass._auto_stage_plan(  # pylint: disable=protected-access
                self._nested_model(), 2
            )
        self.assertEqual(
            stages,
            [
                ["model.embed", "model.layers.0", "model.layers.1"],
                ["model.layers.2", "model.layers.3", "model.norm", "lm_head"],
            ],
        )

    def test_auto_stage_plan_falls_back_without_adapter(self):
        """Models with no pipeline adapter keep the generic top-level split."""
        with patch(
            "hyper_parallel.compile.passes.parallel.pp_pass."
            "resolve_pipeline_layers_fqn",
            side_effect=AttributeError("no config"),
        ):
            stages = PpPass._auto_stage_plan(MiniLLM(), 2)  # pylint: disable=protected-access
        self.assertEqual(stages, [["embed", "lin0"], ["lin1", "head"]])

    def test_tied_embeddings_rejected_for_auto_plan(self):
        """Every graph PP path refuses tied endpoints that would span ranks."""
        model = ContainerModel(num_layers=4)
        model.config = SimpleNamespace(tie_word_embeddings=True)
        with self.assertRaisesRegex(ValueError, "untied"):
            PpPass()._resolve_stage_plan(model, 2)  # pylint: disable=protected-access


class TestPropagateAnchorStages(unittest.TestCase):
    """Backward arg stage propagation reaches its fixpoint in one pass."""

    def test_ragged_size_checks_stay_with_their_producer(self):
        """Keep scalar checks local without letting shape inputs override tensor placement."""
        graph = fx.Graph()
        tokens = graph.placeholder("tokens")
        other = graph.placeholder("other")
        size = graph.call_function(torch.ops.aten.sym_size.int, (tokens, 0))
        size.meta["val"] = 8
        total = graph.call_function(operator.add, (size, size))
        total.meta["val"] = 16
        check = graph.call_function(operator.ge, (total, 0))
        check.meta["autograd_backward"] = True
        view = graph.call_function(torch.ops.aten.view.default, (other, [size, -1]))
        view.meta["autograd_backward"] = True
        graph.output((view, check))
        stages = {tokens: 0, other: 1}
        phases = {tokens: "fwd", other: "fwd"}
        split = PpPass()
        split._classify_forward_nodes(graph, set(), {}, 2, stages, phases)
        split._classify_backward_nodes(graph, set(), 2, stages, phases, {})

        for node, expected in ((total, 0), (check, 0), (view, 1)):
            self.assertEqual(stages[node], expected, f"{node} stage {stages[node]} != {expected}")

    def test_matmul_backward_crosses_as_tensor(self) -> None:
        """A downstream weight gradient pulls the fused backward past the input gradient."""
        graph = fx.Graph()
        grad, hidden, weight = (graph.placeholder(name) for name in ("grad", "hidden", "weight"))
        pair = graph.call_function(torch.ops.aten.matmul_backward.default, (grad, hidden, weight, [True, True]))
        pair.meta["val"] = (torch.empty(2, 3), torch.empty(3, 4))
        dx = graph.call_function(operator.getitem, (pair, 0))
        dw = graph.call_function(operator.getitem, (pair, 1))
        dx.meta["val"], dw.meta["val"] = pair.meta["val"]
        upstream = graph.call_function(torch.neg, (dx,))
        graph.output((upstream, dw))
        module = fx.GraphModule({}, graph)
        stages = {grad: 1, hidden: 0, weight: 1, pair: 0, dx: 0, dw: 1, upstream: 0}
        phases = {node: "fwd" if node.op == "placeholder" else "bwd" for node in stages}

        PpPass._propagate_anchor_stages(module, stages, phases)
        crossing = PpPass._crossing_values(list(graph.nodes), stages, phases, 1, 0, None)
        spec = PpPass._value_spec(crossing, 0, "gradient")
        expected = [("tensor", (2, 3), torch.float32, torch.device("cpu"))]
        self.assertEqual(spec, expected, f"Gradient descriptors {spec} != {expected}")
        self.assertEqual(crossing, [dx], f"Boundary nodes {crossing} != {[dx]}")

    def test_forward_sequence_boundary_follows_consumers(self) -> None:
        """Send one selected item or reuse a whole sequence for mixed consumers."""
        for whole, item_stage in ((False, 1), (True, 1), (True, 0)):
            with self.subTest(whole=whole, item_stage=item_stage):
                graph = fx.Graph()
                value = graph.placeholder("value")
                pair = graph.call_function(torch.chunk, (value, 2))
                pair.meta["val"] = torch.arange(6).chunk(2)
                item = graph.call_function(operator.getitem, (pair, 1))
                item.meta["val"] = pair.meta["val"][1]
                result = graph.call_function(torch.neg, (item,))
                stages = {value: 0, pair: 0, item: item_stage, result: 1}
                if whole:
                    joined = graph.call_function(torch.cat, (pair,))
                    stages[joined] = 1
                    graph.output((result, joined))
                else:
                    graph.output(result)
                phases = dict.fromkeys(stages, "fwd")
                module = fx.GraphModule({}, graph)
                PpPass._propagate_anchor_stages(module, stages, phases)
                graph.lint()
                crossing = PpPass._crossing_values(list(graph.nodes), stages, phases, 0, 1, "fwd")
                expected = [pair] if whole else [item]
                self.assertEqual(crossing, expected, f"Boundary nodes {crossing} != {expected}")

    def test_direct_gradient_keeps_parameter_stage(self) -> None:
        """Unpack on the producer even when the projected tensor is a graph output."""
        graph = fx.Graph()
        value = graph.placeholder("value")
        pair = graph.call_function(torch.chunk, (value, 2))
        sample = torch.arange(6)
        pair.meta["val"] = sample.chunk(2)
        grad = graph.call_function(operator.getitem, (pair, 1))
        grad.meta["val"] = pair.meta["val"][1]
        graph.output((grad,))
        module = fx.GraphModule({}, graph)
        stages = {value: 1, pair: 1, grad: 0}
        phases = {value: "fwd", pair: "bwd", grad: "bwd"}

        PpPass._propagate_anchor_stages(module, stages, phases)
        graph.lint()
        module.recompile()
        crossing = PpPass._crossing_values(list(graph.nodes), stages, phases, 1, 0, None)
        self.assertEqual(stages[grad], 0, f"Gradient stage {stages[grad]} != 0")
        self.assertEqual(crossing, [grad.args[0]], f"Crossing {crossing} != {[grad.args[0]]}")
        torch.testing.assert_close(module(sample)[0], sample[3:])

    def test_backward_gather_cannot_leave_its_shard(self):
        """Reject a downstream dependency without moving the wait or its rematerialized view."""
        graph = fx.Graph()
        shard = graph.placeholder("shard")
        gather = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (shard, 2, "fsdp"))
        gather.meta.update(comm_type="fsdp_all_gather_backward", param_name="layers.0.weight")
        wait = graph.call_function(torch.ops._c10d_functional.wait_tensor, (gather,))
        view = graph.call_function(torch.t, (wait,))
        consumer = graph.call_function(torch.relu, (view,))
        graph.output(consumer)
        stages = {shard: 0, gather: 0, wait: 0, view: 0, consumer: 1}
        phases = {node: "bwd" for node in stages}
        phases[shard] = "fwd"
        original = stages.copy()

        with self.assertRaisesRegex(ValueError, r"stage 1.*layers\.0\.weight.*stage 0"):
            PpPass._propagate_anchor_stages(fx.GraphModule({}, graph), stages, phases)
        self.assertEqual(stages, original, f"Partial stage moves {stages} != {original}")

    def test_transitive_chain_pulled_in_one_reverse_pass(self):
        """Test a downstream-anchored bwd chain pulls its args transitively.

        a2 is anchored to stage 2 while a0/a1 sit on stage 0: the single
        reverse-topological sweep must pull a1 (direct arg) and a0
        (transitive arg) up to stage 2, and leave the fwd-phase input
        placeholder alone.
        """
        g = fx.Graph()
        x = g.placeholder("x")
        a0 = g.call_function(torch.relu, (x,))
        a1 = g.call_function(torch.relu, (a0,))
        a2 = g.call_function(torch.relu, (a1,))
        g.output([a2])
        node_stage = {x: 0, a0: 0, a1: 0, a2: 2}
        node_phase = {x: "fwd", a0: "bwd", a1: "bwd", a2: "bwd"}
        gm = fx.GraphModule({}, g)
        PpPass._propagate_anchor_stages(  # pylint: disable=protected-access
            gm, node_stage, node_phase
        )
        self.assertEqual(node_stage[a2], 2, "anchored node keeps its stage")
        self.assertEqual(node_stage[a1], 2, "direct arg pulled up")
        self.assertEqual(node_stage[a0], 2, "transitive arg pulled up too")
        self.assertEqual(node_stage[x], 0, "fwd-phase arg untouched")


class TestFsdpGradReductionBoundary(unittest.TestCase):
    """FSDP grad-reduction chains stay on the parameter's stage, never P2P."""

    def test_pins_chain_and_excludes_from_crossing(self):
        """Test a reduce_scatter chain is pinned to its parameter stage.

        Mirrors the PP+FSDP cut bug: the autograd gradient is classified on the
        downstream stage, so the reduce_scatter/wait chain (which has no
        FakeTensor ``val``) would otherwise be shipped as a boundary gradient
        — running the collective on the wrong per-stage DP group and failing to
        size the P2P receive buffer.
        """
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.placeholder("y")
        grad = g.call_function(torch.ops.aten.add.Tensor, (x, y))
        grad.meta["val"] = torch.zeros(4)
        contig = g.call_function(torch.ops.aten.contiguous.default, (grad,))
        rs = g.call_function(
            torch.ops._c10d_functional.reduce_scatter_tensor,  # pylint: disable=protected-access
            (contig, "sum", 2, "fsdp"),
        )
        rs.meta["comm_type"] = "fsdp_reduce_scatter"
        contig.meta["fsdp_reduce_scatter_prepare"] = rs.name
        wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor, (rs,)  # pylint: disable=protected-access
        )
        wait.meta["wait_for"] = rs.name
        wait.meta["fsdp_grad_reduction_wait"] = True
        use_wait = g.call_function(torch.ops.aten.add.Tensor, (wait, x))
        use_contig = g.call_function(torch.ops.aten.add.Tensor, (contig, x))
        use_rs = g.call_function(torch.ops.aten.add.Tensor, (rs, x))
        g.output([use_wait, use_contig, use_rs])
        gm = fx.GraphModule({}, g)
        nodes = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]

        stages = {x: 0, y: 1, grad: 1, contig: 1, rs: 1, wait: 1}
        for use in (use_wait, use_contig, use_rs):
            stages[use] = 0
        phase = {n: _BWD for n in stages}

        # Exclusion alone: even with each machinery node having a stage-0 user,
        # none may be shipped as a boundary value.
        crossing_before = PpPass._crossing_values(  # pylint: disable=protected-access
            nodes, dict(stages), phase, 1, 0, None
        )
        for machinery in (contig, rs, wait):
            self.assertNotIn(machinery, crossing_before)

        # Pinning puts the whole reduction chain on the parameter's stage; the
        # untagged autograd gradient above it stays downstream and crosses.
        PpPass._pin_grad_reduction_chain(wait, 0, stages)  # pylint: disable=protected-access
        self.assertEqual(stages[wait], 0)
        self.assertEqual(stages[rs], 0)
        self.assertEqual(stages[contig], 0)
        self.assertEqual(stages[grad], 1, "autograd grad still crosses as P2P")

        crossing_after = PpPass._crossing_values(  # pylint: disable=protected-access
            nodes, stages, phase, 1, 0, None
        )
        self.assertIn(grad, crossing_after)
        for machinery in (contig, rs, wait):
            self.assertNotIn(machinery, crossing_after)

    def test_all_gather_wait_is_not_grad_machinery(self):
        """An FSDP AllGather wait (shares ``wait_for``) is still a legal crossing.

        AllGather waits set the generic ``wait_for`` field too, so keying the
        gradient-machinery predicate on ``wait_for`` would wrongly drop a
        legitimate inter-stage activation boundary. Only the dedicated
        ``fsdp_grad_reduction_wait`` marker (set by the reduction producers)
        identifies gradient reductions.
        """
        g = fx.Graph()
        x = g.placeholder("x")
        ag = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor,  # pylint: disable=protected-access
            (x, 2, "fsdp"),
        )
        ag.meta["comm_type"] = "fsdp_all_gather"
        wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor, (ag,)  # pylint: disable=protected-access
        )
        wait.meta["wait_for"] = ag.name
        use = g.call_function(torch.ops.aten.add.Tensor, (wait, x))
        g.output([use])
        nodes = [n for n in g.nodes if n.op not in ("placeholder", "output")]
        stages = {x: 0, ag: 0, wait: 0, use: 1}
        phase = {n: _FWD for n in stages}

        self.assertFalse(_is_fsdp_grad_machinery(wait))
        crossing = PpPass._crossing_values(  # pylint: disable=protected-access
            nodes, stages, phase, 0, 1, _FWD
        )
        self.assertIn(wait, crossing, "AllGather wait must remain a boundary value")

        # Pinning must not drag the AllGather wait onto another stage.
        PpPass._pin_grad_reduction_chain(wait, 1, stages)  # pylint: disable=protected-access
        self.assertEqual(stages[wait], 0)

    def test_pins_replicated_scale_chain(self):
        """A replicated-branch scale ``mul`` is pinned through its prep tag.

        The all_reduce branch has no reduce_scatter node to own the
        ``fsdp_reduce_scatter_prepare`` tag, so the generic
        ``fsdp_grad_reduction_prepare`` marker keeps the walk going instead of
        stopping at the scale node.
        """
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.placeholder("y")
        grad = g.call_function(torch.ops.aten.add.Tensor, (x, y))
        mul = g.call_function(torch.ops.aten.mul.Tensor, (grad, 0.5))
        mul.meta["fsdp_grad_reduction_prepare"] = True
        ar = g.call_function(
            torch.ops._c10d_functional.all_reduce,  # pylint: disable=protected-access
            (mul, "sum", "fsdp"),
        )
        ar.meta["comm_type"] = "fsdp_all_reduce"
        wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor, (ar,)  # pylint: disable=protected-access
        )
        wait.meta["wait_for"] = ar.name
        wait.meta["fsdp_grad_reduction_wait"] = True
        use = g.call_function(torch.ops.aten.add.Tensor, (wait, x))
        g.output([use])
        stages = {x: 0, y: 1, grad: 1, mul: 1, ar: 1, wait: 1, use: 0}

        PpPass._pin_grad_reduction_chain(wait, 0, stages)  # pylint: disable=protected-access
        self.assertEqual(stages[wait], 0)
        self.assertEqual(stages[ar], 0)
        self.assertEqual(stages[mul], 0)
        self.assertEqual(stages[grad], 1, "untagged autograd grad still crosses")

    def test_source_only_chain_pins_and_slices(self):
        """A source-only PP+TP gradient chain slices cleanly into both stages."""
        for rank in (0, 1):
            with self.subTest(rank=rank):
                gm = _mini_llm_joint_graph()
                model = MiniLLM()
                source_dist = MagicMock()
                source_dist.is_initialized.return_value = True
                source_dist.get_world_size.return_value = 4
                with patch(
                    "hyper_parallel.compile.passes.parallel.fsdp_pass.dist",
                    source_dist,
                ):
                    SourceGradientReductionPass().run(
                        gm,
                        PassConfig(fsdp_enabled=False),
                        model=model,
                        gradient_reductions=dict.fromkeys(
                            ("embed.bias", "lin1.bias"), GradientReduction("sum", 2)
                        ),
                        source_gradient_groups={"embed.bias": "tp"},
                    )
                with _patch_dist(world_size=2, rank=rank):
                    PpPass().run(
                        gm,
                        PassConfig(
                            fsdp_enabled=False,
                            pp_enabled=True,
                            pp_degree=2,
                            pp_microbatch_size=1,
                        ),
                        model=model,
                    )
                expected = (
                    {"embed.weight", "embed.bias", "lin0.weight", "lin0.bias"}
                    if rank == 0
                    else {"lin1.weight", "lin1.bias", "head.weight", "head.bias"}
                )
                self.assertEqual({name for name, _ in model.named_parameters()}, expected)

    def test_pins_through_source_reduction_bridge(self):
        """The source-reduction ``contiguous`` bridge keeps the primary chain.

        ``_insert_source_gradient_reduction`` wraps the primary reduction in a
        ``contiguous``; tagging it as preparation lets the walk reach the inner
        reduce_scatter instead of stopping at the bridge.
        """
        g = fx.Graph()
        x = g.placeholder("x")
        y = g.placeholder("y")
        grad = g.call_function(torch.ops.aten.add.Tensor, (x, y))
        contig = g.call_function(torch.ops.aten.contiguous.default, (grad,))
        rs = g.call_function(
            torch.ops._c10d_functional.reduce_scatter_tensor,  # pylint: disable=protected-access
            (contig, "sum", 2, "fsdp"),
        )
        rs.meta["comm_type"] = "fsdp_reduce_scatter"
        contig.meta["fsdp_reduce_scatter_prepare"] = rs.name
        primary_wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor, (rs,)  # pylint: disable=protected-access
        )
        primary_wait.meta["wait_for"] = rs.name
        primary_wait.meta["fsdp_grad_reduction_wait"] = True
        bridge = g.call_function(torch.ops.aten.contiguous.default, (primary_wait,))
        bridge.meta["fsdp_grad_reduction_prepare"] = True
        src_ar = g.call_function(
            torch.ops._c10d_functional.all_reduce,  # pylint: disable=protected-access
            (bridge, "sum", "fsdp_source_0"),
        )
        src_ar.meta["comm_type"] = "source_all_reduce"
        src_wait = g.call_function(
            torch.ops._c10d_functional.wait_tensor, (src_ar,)  # pylint: disable=protected-access
        )
        src_wait.meta["wait_for"] = src_ar.name
        src_wait.meta["fsdp_grad_reduction_wait"] = True
        use = g.call_function(torch.ops.aten.add.Tensor, (src_wait, x))
        g.output([use])
        stages = {
            x: 0,
            y: 1,
            grad: 1,
            contig: 1,
            rs: 1,
            primary_wait: 1,
            bridge: 1,
            src_ar: 1,
            src_wait: 1,
            use: 0,
        }

        PpPass._pin_grad_reduction_chain(src_wait, 0, stages)  # pylint: disable=protected-access
        for node in (src_wait, src_ar, bridge, primary_wait, rs, contig):
            self.assertEqual(stages[node], 0)
        self.assertEqual(stages[grad], 1, "untagged autograd grad still crosses")


@contextmanager
def _patch_sched_p2p() -> Iterator[dict]:
    """Patch ``dist`` inside ``pp_schedule`` with an in-process P2P shim.

    ``isend``/``irecv`` append to / pop a single queue instead of touching a
    real backend, so both stages can run sequentially in one process and the
    gradient/scaling arithmetic can be checked numerically. The test drives
    two stages strictly in pipeline order (rank 0 sends forward, rank 1 sends
    its boundary grad back later), so one FIFO is enough; both directions key
    on the fixed sender rank 0.
    """
    store: dict = {}

    def isend(tensor: torch.Tensor, dst: int = 0, group: Any = None) -> MagicMock:
        """Queue a detached copy of the value being sent."""
        del dst, group  # the shim routes by fixed sender, not by peer
        store.setdefault(("send", 0), []).append(tensor.detach().clone())
        return MagicMock()

    def irecv(buffer: torch.Tensor, src: int = 0, group: Any = None) -> MagicMock:
        """Fill ``buffer`` from the queue that ``src`` filled."""
        del group
        channel = store.setdefault(("send", 0), [])
        if not channel:
            raise AssertionError(
                f"test P2P shim: nothing queued to receive from rank {src}"
            )
        item = channel.pop(0)
        if buffer.shape == ():
            buffer.fill_(item.reshape(()).to(torch.int64))
        else:
            buffer.copy_(item)
        return MagicMock()

    mock_dist = MagicMock()
    mock_dist.isend.side_effect = isend
    mock_dist.irecv.side_effect = irecv
    mock_dist.get_global_rank.side_effect = lambda _g, r: r
    with patch(_SCHED_DIST_PATH, mock_dist):
        yield store


def _tiny_lm_joint_graph(batch: int = 4):
    """Trace a tiny LM to a joint graph (for the numeric equivalence test).

    Returns ``(joint_graph, model, x, y)`` where ``x``/``y`` have ``batch``
    rows. Tracing is static-shape, so a PP stage must be traced with a
    MICRO-batch sample and then run on the full batch (the schedule slices
    it back into matching micro-batches), exactly as the example does.
    Seed the RNG before calling for reproducible weights.
    """

    class _TracedTinyLM(nn.Module):
        """embed -> lin0 -> relu -> lin1 -> head, next-token CE loss."""

        def __init__(self) -> None:
            """Initialize the four leaf submodules."""
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.lin0 = nn.Linear(8, 8)
            self.lin1 = nn.Linear(8, 8)
            self.head = nn.Linear(8, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Return vocab logits for ``x``."""
            h = self.embed(x)
            h = torch.relu(self.lin0(h))
            return self.head(self.lin1(h))

    def train_fn(model: nn.Module, *, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Cross-entropy over the flattened batch (mean-reduced loss)."""
        logits = model(x)
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )

    torch.manual_seed(0)
    model = _TracedTinyLM().to(torch.float64)  # keep the allclose tolerance tight
    x = torch.randint(0, 16, (batch, 5))
    y = torch.randint(0, 16, (batch, 5))
    with warnings.catch_warnings():
        # Stock torch warns that the autograd-engine hook is absent; the
        # joint graph still captures (the tracer reconstructs the tag).
        warnings.simplefilter("ignore", RuntimeWarning)
        jg = trace_model_graph(model, train_fn, {"x": x, "y": y})
    return jg, model, x, y


def _tiny_gated_joint_graph(batch: int = 4):
    """Joint graph for a tiny LM with THREE model inputs (routing test).

    ``x`` (token ids) and ``aux`` (gate features) are consumed by stage-0
    modules (embed/gate/lin0); ``y`` (labels) feeds the loss glue on the
    last stage. Returns ``(joint_graph, model, x, aux, y)``. Seed the RNG
    before calling for reproducible weights.
    """

    def train_fn(
        model: nn.Module, *, x: torch.Tensor, aux: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """Cross-entropy over the flattened batch (mean-reduced loss)."""
        logits = model(x, aux)
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )

    torch.manual_seed(0)
    model = TinyGatedLM().to(torch.float64)  # keep the allclose tolerance tight
    x = torch.randint(0, 16, (batch, 5))
    aux = torch.randn(batch, 5, 8, dtype=torch.float64)
    y = torch.randint(0, 16, (batch, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        jg = trace_model_graph(model, train_fn, {"x": x, "aux": aux, "y": y})
    return jg, model, x, aux, y


def _tiny_lm_stage_model() -> nn.Module:
    """A fresh model matching ``_tiny_lm_joint_graph``'s module layout."""
    torch.manual_seed(0)

    class _LM(nn.Module):
        """Same layout/init as ``_tiny_lm_joint_graph``'s _TracedTinyLM."""

        def __init__(self) -> None:
            """Initialize embed/lin0/lin1/head."""
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.lin0 = nn.Linear(8, 8)
            self.lin1 = nn.Linear(8, 8)
            self.head = nn.Linear(8, 16)

    return _LM().to(torch.float64)


def _tiny_gated_stage_model() -> nn.Module:
    """A fresh model matching ``_tiny_gated_joint_graph``'s layout."""
    torch.manual_seed(0)
    return TinyGatedLM().to(torch.float64)


class TestScheduleGradEquivalence(unittest.TestCase):
    """PP grads equal the non-PP full-batch mean-loss gradient.

    Regression guard for the loss-scaling fix: the backward sweep must
    divide the summed per-microbatch grads by ``num_microbatches`` (the
    hand-written ``ones_like`` seed inside the traced backward graph means
    the sweep produces un-normalized sums, not a mean). Without the final
    division the grads are ``num_microbatches``x too large. The two
    coincide only when there is a single microbatch, so this test uses a
    batch of 4 split into 2 microbatches of 2 to separate them.
    """

    def test_stage_guards_reject_missing_batch_dimension(self) -> None:
        """Reject scalar replacements before slicing inputs or starting P2P."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
        joint, model, x, y = _tiny_lm_joint_graph(batch=2)
        _run_pp(joint.graph_module, model, 0, cfg)
        with patch.object(joint.graph_module.pp_schedule, "forward") as forward:
            for index, inputs in enumerate(({"x": x[0, 0], "y": y}, {"x": x, "y": y[0, 0]})):
                with self.assertRaisesRegex(ValueError, f"batched input {index}"):
                    run_traced_graph(joint, model, inputs)
            forward.assert_not_called()

    def test_stage_guards_accept_full_batch(self) -> None:
        """Guard the retained stage parameters and the sliced microbatch before P2P."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
        joint, model, x, y = _tiny_lm_joint_graph(batch=2)
        _run_pp(joint.graph_module, model, 0, cfg)
        self.assertIsNone(model.lin1)
        inputs = {"x": x.repeat(2, 1), "y": y.repeat(2, 1)}
        outputs = [torch.zeros(())] + [torch.zeros_like(param) for param in model.parameters()]
        with patch.object(joint.graph_module.pp_schedule, "forward", return_value=outputs) as forward:
            run_traced_graph(joint, model, inputs)
            model.embed.eval()
            with self.assertRaisesRegex(ValueError, "embed.training"):
                run_traced_graph(joint, model, inputs)
            model.embed.train()
            model.embed.weight.requires_grad_(False)
            with self.assertRaisesRegex(ValueError, "Trainable parameter names"):
                run_traced_graph(joint, model, inputs)
            forward.assert_called_once()

    @staticmethod
    def _sweeps(models, scheds, stage0_inputs, stage1_inputs, num_micro):
        """Drive GPipe's private sweeps in pipeline order; return grads per rank.

        Order matches GPipe: stage 0 fwd (queues the activation) -> stage 1 fwd
        -> stage 1 bwd (queues the boundary grad) -> stage 0 bwd, so the
        single-FIFO in-process shim carries each boundary value between the two
        stages' sweeps. Exercises the REAL ``_forward_sweep`` /
        ``_backward_sweep`` where the 1/num_microbatches mean normalization
        lives. Inputs are routed by dataflow: stage 0 owns ``stage0_inputs``
        and the last stage owns ``stage1_inputs``.
        """
        with _patch_sched_p2p() as store:
            state0 = [p.detach() for p in models[0].parameters()]
            state1 = [p.detach() for p in models[1].parameters()]
            s0, s1 = scheds[0], scheds[1]
            user_inputs = [*stage0_inputs, *stage1_inputs]
            owned0 = s0._resolve_microbatches(user_inputs)[1]  # pylint: disable=protected-access
            owned1 = s1._resolve_microbatches(user_inputs)[1]  # pylint: disable=protected-access
            fwd0 = s0._forward_sweep(state0, user_inputs, owned0, num_micro)  # pylint: disable=protected-access
            fwd1 = s1._forward_sweep(state1, user_inputs, owned1, num_micro)  # pylint: disable=protected-access
            grads1 = s1._backward_sweep(state1, fwd1, num_micro)  # pylint: disable=protected-access
            grads0 = s0._backward_sweep(state0, fwd0, num_micro)  # pylint: disable=protected-access
            store.clear()
        return {0: grads0, 1: grads1}

    def test_pp_grads_match_full_batch_mean(self):
        """Test 2-stage PP grads match the reference full-batch grads."""
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2
        )

        # Reference: single-card full-batch gradient on the plain joint graph
        # (traced at the FULL batch, since there is no micro-batching).
        ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=4)
        ref_by_fqn = _reference_grads_by_fqn(ref_jg, ref_model, {"x": x, "y": y})

        # PP: one pruned model + schedule per rank. Each stage is traced with a
        # MICRO-batch sample (static shapes) and then run on the full batch of
        # 4 — the schedule slices it into 2 micro-batches of 2.
        models, scheds = _build_pp_stages(
            lambda: _tiny_lm_joint_graph(batch=2)[0], _tiny_lm_stage_model, cfg
        )
        grads = self._sweeps(
            models, scheds, [x], [y], x.shape[0] // scheds[0].microbatch_size
        )

        pp_by_fqn = {
            **_stage_grads_by_fqn(models[0], grads[0]),
            **_stage_grads_by_fqn(models[1], grads[1]),
        }
        _assert_grads_match(self, pp_by_fqn, ref_by_fqn)

    def test_pp_sum_reduction_keeps_microbatch_sums(self):
        """``pp_grad_reduction='sum'`` returns the un-normalized accumulation."""
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2
        )

        ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=4)
        ref_by_fqn = _reference_grads_by_fqn(ref_jg, ref_model, {"x": x, "y": y})

        models, scheds = _build_pp_stages(
            lambda: _tiny_lm_joint_graph(batch=2)[0],
            _tiny_lm_stage_model,
            cfg,
            pass_kwargs={"pp_grad_reduction": "sum"},
        )
        num_micro = x.shape[0] // scheds[0].microbatch_size
        grads = self._sweeps(models, scheds, [x], [y], num_micro)

        pp_by_fqn = {
            **_stage_grads_by_fqn(models[0], grads[0]),
            **_stage_grads_by_fqn(models[1], grads[1]),
        }
        self.assertEqual(set(pp_by_fqn), set(ref_by_fqn))
        for name, ref_grad in ref_by_fqn.items():
            self.assertTrue(
                torch.allclose(pp_by_fqn[name], ref_grad * num_micro, atol=1e-6, rtol=1e-5),
                f"sum-reduced PP grad for {name} != {num_micro} x reference",
            )

    def test_pp_grads_match_full_batch_mean_with_inductor(self):
        """Test PP stage subgraphs compiled by Inductor keep the same grads."""
        for inductor_mode in ("regional", "full"):
            with self.subTest(inductor_mode=inductor_mode):
                cfg = PassConfig(
                    fsdp_enabled=False,
                    pp_enabled=True,
                    pp_degree=2,
                    pp_microbatch_size=2,
                    inductor_mode=inductor_mode,
                )

                ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=4)
                ref_by_fqn = _reference_grads_by_fqn(
                    ref_jg, ref_model, {"x": x, "y": y}
                )

                models, scheds = _build_pp_stages(
                    lambda: _tiny_lm_joint_graph(batch=2)[0],
                    _tiny_lm_stage_model,
                    cfg,
                )
                for sched in scheds.values():
                    self.assertEqual(
                        sched.fwd_gm.meta.get("inductor_compiled"), inductor_mode
                    )
                    self.assertEqual(
                        sched.bwd_gm.meta.get("inductor_compiled"), inductor_mode
                    )
                grads = self._sweeps(
                    models,
                    scheds,
                    [x],
                    [y],
                    x.shape[0] // scheds[0].microbatch_size,
                )

                pp_by_fqn = {
                    **_stage_grads_by_fqn(models[0], grads[0]),
                    **_stage_grads_by_fqn(models[1], grads[1]),
                }
                _assert_grads_match(self, pp_by_fqn, ref_by_fqn)

    def test_pp_grads_match_full_batch_mean_multi_input(self):
        """Test 3-input routing (two -> stage 0, one -> last) keeps grads.

        Feature: PP kwargs-general user-input routing
        Description: Dataflow-routed user inputs (x/aux -> stage 0,
            y -> last stage) with microbatch slicing per owned input.
        Expectation: PP parameter gradients match the non-PP full-batch
            mean-loss gradients within tolerance.
        """
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2
        )

        ref_jg, ref_model, x, aux, y = _tiny_gated_joint_graph(batch=4)
        ref_by_fqn = _reference_grads_by_fqn(
            ref_jg, ref_model, {"x": x, "aux": aux, "y": y}
        )

        models, scheds = _build_pp_stages(
            lambda: _tiny_gated_joint_graph(batch=2)[0],
            _tiny_gated_stage_model,
            cfg,
        )
        grads = self._sweeps(
            models, scheds, [x, aux], [y], x.shape[0] // scheds[0].microbatch_size
        )

        pp_by_fqn = {
            **_stage_grads_by_fqn(models[0], grads[0]),
            **_stage_grads_by_fqn(models[1], grads[1]),
        }
        _assert_grads_match(self, pp_by_fqn, ref_by_fqn)


class TestUserInputRouting(unittest.TestCase):
    """Dataflow routing of user inputs to their consuming stage."""

    def test_inputs_routed_by_consumer_stage(self):
        """Test x/aux land on stage 0 and y on the last stage.

        Feature: PP kwargs-general user-input routing
        Description: Run PpPass on a 3-input joint graph per rank and
            inspect each stage's schedule routing and fwd placeholders.
        Expectation: user_input_stages == [0, 0, 1]; stage 0's fwd
            subgraph owns pp_input_0/1, stage 1's owns pp_input_2 only.
        """
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
        )
        jg, _, _, _, _ = _tiny_gated_joint_graph(batch=2)
        _, gm, _, _ = _run_pp(
            jg.graph_module,
            TinyGatedLM().to(torch.float64),
            rank=0,
            cfg=cfg,
        )
        sched = gm.pp_schedule
        self.assertEqual(
            sched.user_input_stages, [0, 0, 1], "x/aux -> stage 0, y -> stage 1"
        )
        # Stage 0's fwd subgraph takes its two owned inputs directly.
        phs0 = [n.name for n in sched.fwd_gm.graph.nodes if n.op == "placeholder"]
        self.assertEqual(phs0.count("pp_input_0"), 1)
        self.assertEqual(phs0.count("pp_input_1"), 1)
        self.assertEqual(phs0.count("pp_input_2"), 0)
        # Stage 1's fwd subgraph takes act_in first, then its owned label.
        jg1, _, _, _, _ = _tiny_gated_joint_graph(batch=2)
        _, gm1, _, _ = _run_pp(
            jg1.graph_module,
            TinyGatedLM().to(torch.float64),
            rank=1,
            cfg=cfg,
        )
        self.assertEqual(gm1.pp_schedule.user_input_stages, [0, 0, 1])
        phs1 = [
            n.name for n in gm1.pp_schedule.fwd_gm.graph.nodes if n.op == "placeholder"
        ]
        self.assertEqual(phs1.count("pp_input_2"), 1)
        self.assertEqual(phs1.count("pp_input_0"), 0)

    def test_input_consumed_on_two_stages_is_replicated(self):
        """Test an input feeding two stages is broadcast to both.

        Feature: PP kwargs-general user-input routing
        Description: Trace a graph whose ``x`` feeds the stage-0
            embedding AND the last-stage loss, then run PpPass.
        Expectation: Both stages own the input (no P2P replication of user
            inputs); every rank already receives the full input list.
        """
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
        )
        _, model, x, y = _tiny_lm_joint_graph(batch=2)

        def train_fn(m: nn.Module, *, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            """Consume ``x`` on both stages: embedding AND the loss."""
            logits = m(x)
            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
            return ce + x.float().sum() * 0.0

        torch.manual_seed(0)
        m = TinyLM().to(torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            jg2 = trace_model_graph(m, train_fn, {"x": x, "y": y})
        with _patch_dist(world_size=2, rank=0):
            PpPass().run(jg2.graph_module, cfg, model=model)
        self.assertEqual(jg2.graph_module.pp_schedule.user_input_stage_sets[0], [0, 1])
        self.assertEqual(jg2.graph_module.pp_schedule.user_input_stage_sets[1], [1])

    def test_unconsumed_input_warns_and_rides_last_stage(self):
        """Test an ignored kwarg warns and routes to the last stage.

        Feature: PP kwargs-general user-input routing
        Description: Trace with an ``epoch`` kwarg train_fn never reads,
            run PpPass capturing the pp_pass logger.
        Expectation: A not-consumed warning is logged and the input is
            routed to the last stage (user_input_stages == [0, 1, 1]).
        """
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
        )
        _, _, x, y = _tiny_lm_joint_graph(batch=2)
        # The traced graph already carries the (x, y) leaves; piggyback an
        # unconsumed scalar by re-tracing with an extra ignored kwarg.
        torch.manual_seed(0)
        model = TinyLM().to(torch.float64)

        def train_fn(
            m: nn.Module, *, x: torch.Tensor, y: torch.Tensor, epoch: int
        ) -> torch.Tensor:
            """Ignore ``epoch`` entirely (it stays an unconsumed leaf)."""
            del epoch
            logits = m(x)
            return torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            jg2 = trace_model_graph(model, train_fn, {"x": x, "y": y, "epoch": 7})
        with self.assertLogs(
            "hyper_parallel.compile.passes.parallel.pp_pass", level="WARNING"
        ) as logs:
            _, gm, _, _ = _run_pp(
                jg2.graph_module, TinyLM().to(torch.float64), rank=0, cfg=cfg
            )
        self.assertTrue(
            any("not consumed" in line for line in logs.output),
            f"expected an unconsumed-input warning, got {logs.output}",
        )
        self.assertEqual(gm.pp_schedule.user_input_stages, [0, 1, 1])


class TestScheduleGPipe(unittest.TestCase):
    """Schedule driver logic with mocked subgraphs and mocked dist."""

    def _make_sched(
        self, fwd_ret, bwd_ret, stage_idx=1, pp_degree=3, **kwargs
    ):
        """Build a schedule whose subgraphs and P2P are fully mocked."""
        sched = ScheduleGPipe(
            fwd_gm=MagicMock(return_value=fwd_ret),
            bwd_gm=MagicMock(return_value=bwd_ret),
            stage_idx=stage_idx,
            pp_degree=pp_degree,
            num_state=1,
            num_trainable=len(bwd_ret) - 1,
            num_send=0 if stage_idx == pp_degree - 1 else 1,
            grad_send_count=0 if stage_idx == 0 else 1,
            microbatch_size=2,
            pp_group=MagicMock(),
            recv_spec=(
                [("tensor", (4, 4), torch.float32, torch.device("cpu"))]
                if stage_idx > 0
                else []
            ),
            grad_recv_spec=(
                [("tensor", (4, 4), torch.float32, torch.device("cpu"))]
                if stage_idx < pp_degree - 1
                else []
            ),
            # Input routed to stage 0, label to the last stage.
            user_input_stages=(0, pp_degree - 1),
            **kwargs,
        )
        return sched

    def test_pp_main_grad_casts_before_accumulation(self) -> None:
        """BF16 loses the unit increment at 256 unless the first sum is FP32."""
        model = MiniLLM().bfloat16()
        config = FSDP2Config(
            wrapper_class=["Linear"],
            mix_precision=FSDP2MixedPrecisionConfig(param_dtype="float32", reduce_dtype="bfloat16"),
        )
        compiler = GraphCompiler(
            model, MagicMock(), PassConfig(pp_enabled=True, pp_degree=2, fsdp_enabled=True),
            device=torch.device("cpu"),
            trainer_config=SimpleNamespace(fsdp_config=config, optimizer=SimpleNamespace(fp32_main_params=True)),
        )
        compiler._mixed_precision = compiler._build_mixed_precision()
        gm = _mini_llm_joint_graph()
        with _patch_dist(rank=1):
            PpPass().run(
                gm, PassConfig(pp_enabled=True, pp_degree=2, fsdp_enabled=False),
                model=model, pp_grad_dtypes=compiler._build_pass_kwargs()["pp_grad_dtypes"],
            )
        compiler._joint_graph = SimpleNamespace(graph_module=gm, state_fqns=gm.state_fqns)
        grads = []
        for value in (256, 1):
            grads = gm.pp_schedule._accumulate_grads(grads, [torch.full_like(p, value) for p in model.parameters()])
        compiler._accumulate_grads(grads)
        for param in model.parameters():
            self.assertIsNone(param.grad)
            torch.testing.assert_close(param.main_grad, torch.full_like(param, 257, dtype=torch.float32))

    def test_middle_stage_grads_averaged_and_p2p_issued(self):
        """Test microbatch loop: recv -> fwd -> send, grads mean over mb."""
        state = [torch.zeros(4, 4)]
        fwd_ret = (torch.ones(4, 4), torch.zeros(4), torch.zeros(4))
        g1, g2 = torch.ones(4), torch.full((4,), 3.0)
        bwd_ret = (g1, g2, torch.ones(4, 4))  # 2 grads + boundary grad
        sched = self._make_sched(fwd_ret, bwd_ret, stage_idx=1, pp_degree=3)

        with patch(_SCHED_DIST_PATH) as mock_dist:
            mock_dist.isend.return_value = MagicMock()
            mock_dist.irecv.return_value = MagicMock()
            mock_dist.get_global_rank.side_effect = lambda _g, r: r
            input_batch = torch.zeros(4, 8)  # 2 microbatches of 2
            label = torch.zeros(4, 8)
            loss, *grads = sched(*state, input_batch, label)

        # fwd called once per microbatch with (*state, act_in)
        self.assertEqual(sched.fwd_gm.call_count, 2)
        fwd_args = sched.fwd_gm.call_args_list[0].args
        self.assertEqual(len(fwd_args), 2, "(*state, act_in) for a middle stage")
        self.assertEqual(tuple(fwd_args[1].shape), (4, 4))
        # bwd called once per microbatch with (*state, grad_in, *fwd_outs)
        self.assertEqual(sched.bwd_gm.call_count, 2)
        # The traced backward seeds its own loss gradient, so the sweep
        # accumulates un-normalized sums over the 2 microbatches and then
        # divides by num_microbatches: (1+1)/2 and (3+3)/2.
        self.assertTrue(torch.allclose(grads[0], torch.full((4,), 1.0)))
        self.assertTrue(torch.allclose(grads[1], torch.full((4,), 3.0)))
        # non-last stage loss is a zero placeholder
        self.assertTrue(torch.allclose(loss, torch.zeros(())))
        # async sends: act_out + boundary grad, once per microbatch each
        self.assertEqual(mock_dist.isend.call_count, 4)
        # receives: act_in (fwd) + grad_in (bwd), once per microbatch each
        self.assertEqual(mock_dist.irecv.call_count, 4)

    def test_sum_reduction_publishes_loss_and_metrics(self):
        """``grad_reduction='sum'`` keeps sums and publishes loss/metric rows."""
        for num_metrics, fwd_extra in ((1, (torch.full((), 2.0),)), (0, ())):
            with self.subTest(num_metrics=num_metrics):
                sched = ScheduleGPipe(
                    fwd_gm=MagicMock(
                        return_value=(torch.full((), 1.0), *fwd_extra)
                    ),
                    bwd_gm=MagicMock(
                        return_value=(torch.ones(4), torch.full((4,), 3.0))
                    ),
                    stage_idx=2,
                    pp_degree=3,
                    num_state=1,
                    num_trainable=2,
                    num_send=0,
                    grad_send_count=0,
                    microbatch_size=2,
                    pp_group=MagicMock(),
                    recv_spec=[("tensor", (4, 4), torch.float32, torch.device("cpu"))],
                    grad_recv_spec=[],
                    user_input_stages=(0, 2),
                    grad_reduction="sum",
                    num_metric_outputs=num_metrics,
                )

                with patch(_SCHED_DIST_PATH) as mock_dist:
                    mock_dist.isend.return_value = MagicMock()
                    mock_dist.irecv.return_value = MagicMock()
                    mock_dist.get_global_rank.side_effect = lambda _g, r: r
                    mock_dist.broadcast.side_effect = lambda tensor, **_kw: tensor
                    loss, *rest = sched(
                        [torch.zeros(4, 4)], torch.zeros(4, 8), torch.zeros(4, 8)
                    )

                grads, metrics = rest[:2], rest[2:]
                # 2 microbatches of un-normalized sums: no division.
                self.assertTrue(torch.allclose(grads[0], torch.full((4,), 2.0)))
                self.assertTrue(torch.allclose(grads[1], torch.full((4,), 6.0)))
                self.assertTrue(torch.allclose(loss, torch.full((), 2.0)))
                self.assertEqual(len(metrics), num_metrics)
                if num_metrics:
                    self.assertTrue(torch.allclose(metrics[0], torch.full((), 4.0)))
                self.assertEqual(mock_dist.broadcast.call_count, 1)
                self.assertEqual(
                    tuple(sched.last_microbatch_rows.shape), (2, 1 + num_metrics)
                )

    def test_sum_reduction_publishes_from_the_loss_stage(self):
        """A non-loss stage broadcasts the loss stage's rows under sum mode."""
        sched = ScheduleGPipe(
            fwd_gm=MagicMock(),
            bwd_gm=MagicMock(),
            stage_idx=0,
            pp_degree=3,
            num_state=1,
            num_trainable=1,
            num_send=0,
            grad_send_count=0,
            microbatch_size=2,
            pp_group=MagicMock(),
            recv_spec=[],
            grad_recv_spec=[],
            user_input_stages=(0,),
            grad_reduction="sum",
            num_metric_outputs=1,
        )
        captured = {}

        def _broadcast(tensor, **kwargs):
            captured["src"] = kwargs["src"]
            tensor[:, 0] = torch.tensor([3.0, 5.0])
            tensor[:, 1] = torch.tensor([7.0, 11.0])

        with patch(_SCHED_DIST_PATH) as mock_dist:
            mock_dist.get_global_rank.side_effect = lambda _g, r: r
            mock_dist.broadcast.side_effect = _broadcast
            loss, metrics = sched._finalize_step_outputs(  # pylint: disable=protected-access
                2, [torch.zeros(4, 8)]
            )

        # The loss lives on virtual stage pp_degree - 1 -> global rank 2.
        self.assertEqual(captured["src"], 2)
        self.assertEqual(loss.item(), 8.0)
        self.assertEqual(metrics[0].item(), 18.0)
        self.assertEqual(sched.last_microbatch_rows[0, 0].item(), 3.0)

    def test_microbatch_split_and_scalar_slicing(self):
        """0-dim/scalar inputs never define the batch dim and are indexed."""
        sched = self._make_sched(
            (torch.ones(4, 4),), (torch.ones(4),), stage_idx=0, pp_degree=3
        )
        scalar, batch = torch.tensor(7), torch.zeros(4, 8)
        num_microbatches, _ = sched._resolve_microbatches(  # pylint: disable=protected-access
            [scalar, batch]
        )
        self.assertEqual(num_microbatches, 2)
        sliced = sched._owned_microbatch_inputs(  # pylint: disable=protected-access
            [batch, scalar, "flag"], [0, 1, 2], 1, num_microbatches
        )
        self.assertEqual(tuple(sliced[0].shape), (2, 8))
        self.assertEqual(sliced[1].item(), 7)
        self.assertEqual(sliced[2], "flag")

        # Traced 0-dim inputs carry one value per microbatch at runtime.
        sched = self._make_sched(
            (torch.ones(4, 4),), (torch.ones(4),),
            stage_idx=0, pp_degree=3, user_input_ndims=(0, 1),
        )
        counts = torch.tensor([3, 5])
        num_microbatches, _ = sched._resolve_microbatches(  # pylint: disable=protected-access
            [counts, batch]
        )
        self.assertEqual(num_microbatches, 2)
        self.assertEqual(
            sched._owned_microbatch_inputs(  # pylint: disable=protected-access
                [counts, batch], [0, 1], 0, num_microbatches
            )[0].item(),
            3,
        )
        self.assertEqual(
            sched._owned_microbatch_inputs(  # pylint: disable=protected-access
                [counts, batch], [0, 1], 1, num_microbatches
            )[0].item(),
            5,
        )

    def test_microbatch_input_guards(self):
        """Scalar-stack arity and batched leading dim mismatches fail."""
        sched = self._make_sched(
            (torch.ones(4, 4),), (torch.ones(4),),
            stage_idx=0, pp_degree=3, user_input_ndims=(0, 1),
        )
        with self.assertRaisesRegex(ValueError, "per-microbatch scalar"):
            sched._owned_microbatch_inputs(  # pylint: disable=protected-access
                [torch.tensor([1, 2, 3]), torch.zeros(4, 8)], [0, 1], 0, 2
            )
        sched = self._make_sched(
            (torch.ones(4, 4),), (torch.ones(4),), stage_idx=0, pp_degree=3
        )
        with self.assertRaisesRegex(ValueError, "leading dim"):
            sched._owned_microbatch_inputs(  # pylint: disable=protected-access
                [torch.zeros(3, 8)], [0], 0, 2
            )

    def test_whole_tuple_round_trip(self) -> None:
        """Preserve nested slots and send only concrete leaves in wire order."""
        sample = torch.arange(6).reshape(2, 3).t()
        value = (sample, [None, 7, sample.float()])
        node = fx.Graph().placeholder("pair")
        node.meta["val"] = value
        spec = PpPass._value_spec([node], 0, "gradient")
        schedule = self._make_sched((), (sample,))
        with _patch_sched_p2p() as store:
            schedule._send_values([value], 0, 0)
            count = len(store[("send", 0)])
            self.assertEqual(count, 3, f"Wire count {count} != 3")
            received = schedule._recv_values(spec, 1)
            schedule._flush_pending_sends()
        self.assertIsInstance(received[0], tuple)
        self.assertIsInstance(received[0][1], list)
        torch.testing.assert_close(received, [value])

    def test_scalar_boundary_values_packed_as_int64(self):
        """Test sym_size-style scalars ship as 0-d int64 and arrive as ints."""
        state = [torch.zeros(4, 4)]
        fwd_ret = (torch.ones(4, 4), 8, torch.zeros(4))  # act, scalar, saved
        bwd_ret = (torch.ones(4),)  # 1 grad, no boundary grad (stage 0)
        sched = ScheduleGPipe(
            fwd_gm=MagicMock(return_value=fwd_ret),
            bwd_gm=MagicMock(return_value=bwd_ret),
            stage_idx=1,
            pp_degree=2,
            num_state=1,
            num_trainable=1,
            num_send=0,
            grad_send_count=0,
            microbatch_size=1,
            pp_group=MagicMock(),
            recv_spec=[
                ("tensor", (4, 4), torch.float32, torch.device("cpu")),
                ("scalar",),
            ],
            grad_recv_spec=[],
            user_input_stages=(0, 1),
        )
        sched.is_last = True

        with patch(_SCHED_DIST_PATH) as mock_dist:
            mock_dist.isend.return_value = MagicMock()
            mock_dist.irecv.return_value = MagicMock()
            mock_dist.get_global_rank.side_effect = lambda _g, r: r

            def fake_irecv(  # pylint: disable=unused-argument
                buffer: torch.Tensor, src: int = 0, group: Any = None
            ) -> MagicMock:
                """Fill scalar buffers with 8 so item() returns an int."""
                if buffer.shape == ():
                    buffer.fill_(8)
                return MagicMock()

            mock_dist.irecv.side_effect = fake_irecv
            loss, *grads = sched(*state, torch.zeros(1, 8), torch.zeros(1, 8))

        fwd_args = sched.fwd_gm.call_args_list[0].args
        # (*state, act_in, scalar) — scalar arrived as a Python int
        self.assertIsInstance(fwd_args[2], int)
        self.assertEqual(fwd_args[2], 8)
        # last stage: real loss returned
        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(len(grads), 1)

    def test_batch_not_divisible_rejected(self):
        """Test an indivisible batch size fails loudly."""
        sched = self._make_sched(
            (torch.ones(4, 4),), (torch.ones(4),), stage_idx=0, pp_degree=3
        )
        with patch(_SCHED_DIST_PATH) as mock_dist:
            mock_dist.isend.return_value = MagicMock()
            mock_dist.irecv.return_value = MagicMock()
            mock_dist.get_global_rank.side_effect = lambda _g, r: r
            with self.assertRaises(ValueError) as ctx:
                sched(torch.zeros(4, 4), torch.zeros(3, 7), torch.zeros(3, 7))
        self.assertIn("microbatch", str(ctx.exception))


class TestScheduleMicroListInputs(unittest.TestCase):
    """Whole-step micro-list mode indexes per microbatch without slicing."""

    def _make_sched(self, schedule_cls=ScheduleGPipe, **kwargs):
        """Build a schedule with the default PP metadata for micro-list tests."""
        params = {
            "fwd_gm": MagicMock(),
            "bwd_gm": MagicMock(),
            "stage_idx": 1,
            "pp_degree": 3,
            "num_state": 1,
            "num_trainable": 1,
            "num_send": 1,
            "grad_send_count": 1,
            "microbatch_size": 2,
            "pp_group": MagicMock(),
            "user_input_stages": (1, 1),
            "num_microbatches": 2,
        }
        params.update(kwargs)
        return schedule_cls(**params)

    def test_split_inputs_regroup_and_index_without_slicing(self) -> None:
        """Flat field-major inputs regroup per field and index verbatim."""
        sched = self._make_sched()
        x0, x1 = torch.arange(3).reshape(1, 3), torch.arange(3).reshape(1, 3) + 10
        y0, y1 = torch.tensor(4.0), torch.tensor(6.0)
        state, grouped = sched._split_inputs([
            torch.zeros(1, 4), x0, x1, y0, y1,
        ])
        self.assertEqual(len(state), 1)
        self.assertEqual(len(grouped), 2)
        self.assertIs(grouped[0][1], x1)
        self.assertIs(grouped[1][1], y1)
        num_microbatches, owned = sched._resolve_microbatches(grouped)
        self.assertEqual((num_microbatches, owned), (2, [0, 1]))
        # Non-batch-aligned shapes index verbatim; legacy slicing would raise.
        mb1 = sched._owned_microbatch_inputs(grouped, owned, 1, num_microbatches)
        self.assertIs(mb1[0], x1)
        self.assertIs(mb1[1], y1)

    def test_split_inputs_rejects_wrong_arity(self) -> None:
        """The micro-list arity is fields x microbatches."""
        sched = self._make_sched()
        with self.assertRaisesRegex(RuntimeError, "field.*microbatch"):
            sched._split_inputs([torch.zeros(1, 4), torch.zeros(1, 4)])

    def test_one_f1b_micro_list_indexes_verbatim(self) -> None:
        """Schedule1F1B shares the micro-list regrouping and direct indexing."""
        sched = self._make_sched(schedule_cls=Schedule1F1B)
        x0, x1 = torch.zeros(1, 3), torch.ones(1, 3)
        y0, y1 = torch.tensor(4.0), torch.tensor(6.0)
        _, grouped = sched._split_inputs([torch.zeros(1, 4), x0, x1, y0, y1])
        num_microbatches, owned = sched._resolve_microbatches(grouped)
        self.assertEqual((num_microbatches, owned), (2, [0, 1]))
        mb1 = sched._owned_microbatch_inputs(grouped, owned, 1, num_microbatches)
        self.assertIs(mb1[0], x1)
        self.assertIs(mb1[1], y1)

    def test_interleaved_micro_list_fixes_count_and_indexes(self) -> None:
        """Interleaved schedule uses the build-time count and indexes directly."""
        sched = ScheduleInterleaved1F1B(
            fwd_gms=[nn.Module()],
            bwd_gms=[nn.Module()],
            stage_indices=[0],
            num_stages=2,
            pp_degree=2,
            state_positions=[[0]],
            num_states=[1],
            num_trainables=[1],
            num_sends=[1],
            grad_send_counts=[1],
            microbatch_size=2,
            user_input_stages=(0,),
            user_input_stage_sets=([0],),
            num_microbatches=2,
        )
        self.assertEqual(sched._resolve_num_microbatches([]), 2)
        x0, x1 = torch.zeros(1, 3), torch.ones(1, 3)
        grouped = [[x0, x1]]
        self.assertIs(sched._owned_microbatch_inputs(grouped, [0], 1, 2)[0], x1)


class TestSchedule1F1B(unittest.TestCase):
    """1F1B guard: ``num_microbatches < pp_degree`` fails loudly."""

    def test_requires_enough_microbatches(self):
        """Test the schedule rejects a pipeline it has too few turns for."""
        sched = Schedule1F1B(
            fwd_gm=MagicMock(),
            bwd_gm=MagicMock(),
            stage_idx=0,
            pp_degree=3,
            num_state=1,
            num_trainable=1,
            num_send=1,
            grad_send_count=0,
            microbatch_size=2,
            user_input_stages=(0,),
        )
        with self.assertRaises(ValueError) as ctx:
            sched(torch.zeros(4, 4), torch.zeros(4, 8))
        self.assertIn("1F1B requires", str(ctx.exception))


class TestScheduleRegistry(unittest.TestCase):
    """Registry / PassConfig name consistency and lookup."""

    def test_registry_and_lookup(self):
        """Registry matches ``PP_SCHEDULES``; names resolve; unknown rejected."""
        self.assertEqual(set(SCHEDULE_REGISTRY), set(PP_SCHEDULES))
        self.assertIs(get_schedule_class("1F1B"), Schedule1F1B)
        self.assertIs(get_schedule_class("gpipe"), ScheduleGPipe)
        with self.assertRaises(ValueError) as ctx:
            get_schedule_class("zbv")
        self.assertIn("pp_schedule", str(ctx.exception))


class TestPpPassScheduleSelection(unittest.TestCase):
    """``PpPass`` installs the schedule named by ``PassConfig.pp_schedule``."""

    def test_lazy_compile_skipped_pipeline(self) -> None:
        """Keep the full trace sample when the pipeline pass skips partitioning."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
        model = TinyLM()
        compiler = GraphCompiler(model, lambda model, x: model(x).sum(), cfg)
        x = torch.randint(0, 16, (3, 5))
        with _patch_dist(initialized=False):
            loss, _ = compiler.forward_backward(x=x)
        torch.testing.assert_close(loss, model(x).sum())

    def test_lazy_compile_inferred_single_stage(self) -> None:
        """All ranks belong to FSDP, so mesh initialization resolves PP to one stage."""
        cfg = PassConfig(fsdp_enabled=True, fsdp_degree=2, pp_enabled=True, pp_microbatch_size=2)
        model = TinyLM()
        compiler = GraphCompiler(model, lambda model, x: model(x).sum(), cfg)
        x = torch.randint(0, 16, (3, 5))
        with (
            _patch_dist(world_size=2) as backend,
            patch("hyper_parallel.compile.compiler.dist", backend),
            patch("hyper_parallel.compile.compiler.init_device_mesh"),
            patch("hyper_parallel.compile.compiler._register_process_group"),
        ):
            loss, _ = compiler.forward_backward(x=x)
        self.assertEqual(cfg.pp_degree, 1)
        torch.testing.assert_close(loss, model(x).sum())

    def test_differentiable_input_slices(self) -> None:
        """Explicit and lazy compilation accept slices when leaf and view flags are unused."""
        x = torch.randint(0, 16, (4, 5))
        aux = torch.randn(4, 5, 8, requires_grad=True)
        for explicit in (True, False):
            with self.subTest(explicit=explicit), _patch_dist(), patch.object(ScheduleGPipe, "forward") as forward:
                cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
                model = TinyGatedLM()
                compiler = GraphCompiler(model, lambda model, x, aux: model(x, aux).sum(), cfg)
                if explicit:
                    compiler.compile(x=x[:2], aux=aux[:2].detach().requires_grad_())

                forward.side_effect = lambda *args, _model=model: (
                    torch.tensor(0.),
                    *(torch.zeros_like(p) for p in _model.parameters()),
                )
                compiler.forward_backward(x=x, aux=aux)
                forward.assert_called_once()

    def test_lazy_compile_full_batch(self) -> None:
        """Trace two rows but pass all four to the schedule on first use and replay."""
        cfg = PassConfig(fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=2)
        model = TinyLM()
        compiler = GraphCompiler(model, lambda model, x: model(x).sum(), cfg)
        x = torch.randint(0, 16, (4, 5))
        with _patch_dist(), patch.object(ScheduleGPipe, "forward") as forward:
            forward.side_effect = lambda *args: (torch.tensor(0.), *(torch.zeros_like(p) for p in model.parameters()))
            compiler.forward_backward(x=x)
            compiler.forward_backward(x=x)
            self.assertEqual(forward.call_count, 2)
            self.assertIs(forward.call_args.args[-1], x)
        self.assertEqual(compiler._joint_graph.inputs[0]["shape"], (2, 5))

    def test_installs_configured_schedule(self):
        """Test the default installs GPipe; ``pp_schedule='1f1b'`` installs 1F1B."""
        gm = _mini_llm_joint_graph()
        _run_pp(gm, MiniLLM(), rank=0)
        self.assertIsInstance(gm.pp_schedule, ScheduleGPipe)

        gm = _mini_llm_joint_graph()
        cfg = PassConfig(
            fsdp_enabled=False,
            pp_enabled=True,
            pp_degree=2,
            pp_microbatch_size=1,
            pp_schedule="1f1b",
        )
        _run_pp(gm, MiniLLM(), rank=0, cfg=cfg)
        self.assertIsInstance(gm.pp_schedule, Schedule1F1B)

    def test_drops_traced_loss_dict_outputs(self):
        """Metrics that are not last-stage forward values are dropped."""
        gm = _mini_llm_joint_graph()
        gm.loss_dict_keys = ["foundation_loss"]
        with self.assertLogs(
            "hyper_parallel.compile.passes.parallel.pp_pass", level="WARNING"
        ) as logs:
            _run_pp(gm, MiniLLM(), rank=0)
        self.assertEqual(gm.loss_dict_keys, [])
        self.assertIn("foundation_loss", "".join(logs.output))

    def test_exports_last_stage_loss_dict_metrics(self):
        """A last-stage forward metric rides the schedule's trailing outputs."""
        gm = _mini_llm_joint_graph(metric=True)
        _run_pp(gm, MiniLLM(), rank=1)
        self.assertEqual(gm.loss_dict_keys, ["foundation_loss"])
        sched = gm.pp_schedule
        self.assertEqual(sched.num_metric_outputs, 1)

        def _fwd_outputs(schedule: Any) -> List[fx.Node]:
            """Return the forward subgraph's output nodes in order."""
            output = next(n for n in schedule.fwd_gm.graph.nodes if n.op == "output")
            return list(output.args[0])

        with_metric = _fwd_outputs(sched)
        baseline = _mini_llm_joint_graph(metric=False)
        _run_pp(baseline, MiniLLM(), rank=1)
        without_metric = _fwd_outputs(baseline.pp_schedule)
        self.assertEqual(
            len(with_metric),
            len(without_metric) + 1,
            "the exported metric must be one extra forward output",
        )
        # The schedule captures the tail slice as metrics; the very last output
        # must be the traced scalar metric, not a saved activation.
        metric_val = with_metric[-1].meta.get("val")
        self.assertIsInstance(metric_val, torch.Tensor)
        self.assertEqual(metric_val.ndim, 0)

    def test_drops_only_non_exportable_loss_dict_metrics(self):
        """A non-exportable diagnostic must not drop exportable loss metrics."""
        gm = _mini_llm_joint_graph(metric=True, bad_metric=True)
        with self.assertLogs(
            "hyper_parallel.compile.passes.parallel.pp_pass", level="WARNING"
        ) as logs:
            _run_pp(gm, MiniLLM(), rank=1)
        self.assertEqual(gm.loss_dict_keys, ["foundation_loss"])
        self.assertEqual(gm.pp_schedule.num_metric_outputs, 1)
        self.assertIn("embed_metric", "".join(logs.output))

    def test_grad_reduction_kwarg_reaches_the_schedule(self):
        """``pp_grad_reduction`` selects the schedule's microbatch reduction."""
        gm = _mini_llm_joint_graph()
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
        )
        with _patch_dist(world_size=2, rank=0):
            PpPass().run(
                gm, cfg, model=MiniLLM(), pp_grad_reduction="sum"
            )
        self.assertEqual(gm.pp_schedule.grad_reduction, "sum")


@contextmanager
def _patch_threaded_p2p() -> Iterator[Any]:
    """Patch ``dist`` with a thread-safe, per-``(src, dst)`` FIFO queue shim.

    Stages run in their own thread and identify through the yielded
    thread-local ``rank``; ``isend``/``irecv`` need no distributed backend.
    ``isend``'s returned ``Work.wait`` only returns once the matching
    ``irecv`` consumed the value, so a schedule that waits on a transfer the
    peer has not posted blocks here and surfaces as a test error instead of
    passing silently. A plain namespace (not ``MagicMock``) is used so mock
    call history cannot pin the very buffers whose release these tests assert.
    """
    tls = threading.local()
    queues: dict = {}
    lock = threading.Lock()

    def _queue_for(key: tuple) -> "queue.Queue":
        with lock:
            return queues.setdefault(key, queue.Queue())

    def _await_delivery(delivered: threading.Event, label: str) -> None:
        """Fail if a send is waited for before the peer received the value."""
        if not delivered.wait(timeout=30):
            raise AssertionError(
                f"isend {label} waited before the peer received the value"
            )

    def isend(tensor: torch.Tensor, dst: int = 0, group: Any = None) -> Any:
        """Queue a detached copy; ``wait`` completes once the peer receives it."""
        del group
        delivered = threading.Event()
        _queue_for((tls.rank, dst)).put((tensor.detach().clone(), delivered))
        sender = tls.rank
        return SimpleNamespace(
            wait=lambda: _await_delivery(delivered, f"rank {sender}->{dst}")
        )

    def irecv(buffer: torch.Tensor, src: int = 0, group: Any = None) -> Any:
        """Fill ``buffer`` from the queue the source stage filled."""
        del group
        item, delivered = _queue_for((src, tls.rank)).get(timeout=30)
        if buffer.shape == ():
            buffer.fill_(item.reshape(()).to(torch.int64))
        else:
            buffer.copy_(item)
        delivered.set()
        return SimpleNamespace(wait=lambda: None)

    shim = SimpleNamespace(
        isend=isend,
        irecv=irecv,
        get_global_rank=lambda _group, rank: rank,
    )
    with patch(_SCHED_DIST_PATH, shim):
        yield tls


def _three_stage_1f1b() -> Tuple[Dict[int, nn.Module], Dict[int, Any]]:
    """Build the degree-3 1F1B stage set.

    Stages are traced at the ``pp_microbatch_size=2`` sample (static shapes)
    and run on whatever full batch the caller feeds the schedules.
    """
    cfg = PassConfig(
        fsdp_enabled=False,
        pp_enabled=True,
        pp_degree=3,
        pp_microbatch_size=2,
        pp_schedule="1f1b",
    )
    return _build_pp_stages(
        lambda: _tiny_lm_joint_graph(batch=2)[0],
        _tiny_lm_stage_model,
        cfg,
        pp_degree=3,
    )


def _run_threaded_1f1b(
    models: Dict[int, nn.Module],
    scheds: Dict[int, Any],
    x: torch.Tensor,
    y: torch.Tensor,
) -> Tuple[Dict[int, Any], Dict[int, BaseException], List[threading.Thread]]:
    """Run every stage's full 1F1B step concurrently on the threaded shim.

    Returns ``(results, errors, alive_threads)``: a non-empty ``errors`` means
    a stage raised; a non-empty ``alive_threads`` means the schedules
    deadlocked.
    """
    states = {r: [p.detach() for p in models[r].parameters()] for r in models}
    results: Dict[int, Any] = {}
    errors: Dict[int, BaseException] = {}

    def run_stage(rank: int, tls: Any) -> None:
        """Run one stage's full 1F1B step under its thread-local rank."""
        tls.rank = rank
        try:
            results[rank] = scheds[rank](*states[rank], x, y)
        except Exception as exc:  # pylint: disable=broad-except
            errors[rank] = exc

    with _patch_threaded_p2p() as tls:
        threads = [
            threading.Thread(target=run_stage, args=(rank, tls)) for rank in models
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
    return results, errors, [thread for thread in threads if thread.is_alive()]


def _assert_threaded_grads_match(
    case: unittest.TestCase,
    models: Dict[int, nn.Module],
    scheds: Dict[int, Any],
    results: Dict[int, Any],
    ref_by_fqn: Dict[str, torch.Tensor],
    schedule_cls: type = Schedule1F1B,
) -> None:
    """Assert every stage's returned grads (slot 1:) cover and match the reference."""
    pp_by_fqn: Dict[str, torch.Tensor] = {}
    for rank in models:
        case.assertIsInstance(scheds[rank], schedule_cls)
        pp_by_fqn.update(_stage_grads_by_fqn(models[rank], results[rank][1:]))
    _assert_grads_match(case, pp_by_fqn, ref_by_fqn)


class TestSchedule1F1BGradEquivalence(unittest.TestCase):
    """1F1B grads equal the non-PP full-batch mean-loss gradient.

    Three stages run concurrently against the threaded FIFO shim, exercising
    the REAL warmup/steady/cooldown loop and its deadlock-freedom. The shim
    completes a send's ``Work.wait`` only after the peer's ``irecv``, so these
    cases also pin the schedule's "wait only after the peer consumed the
    values" invariant.
    """

    def test_pp_grads_match_full_batch_mean(self):
        """Test degree-3 1F1B grads match the full-batch mean gradient."""
        # Four microbatches cover warmup, steady turns, and cooldown on every
        # stage.
        ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=8)
        ref_by_fqn = _reference_grads_by_fqn(ref_jg, ref_model, {"x": x, "y": y})
        models, scheds = _three_stage_1f1b()
        results, errors, alive = _run_threaded_1f1b(models, scheds, x, y)
        self.assertFalse(alive, "1F1B schedule deadlocked across stages")
        self.assertFalse(errors, f"stage raised: {errors}")
        _assert_threaded_grads_match(self, models, scheds, results, ref_by_fqn)

    def test_pp_grads_match_full_batch_mean_mb_equals_degree(self):
        """Test the ``num_microbatches == pp_degree`` edge keeps grads correct.

        Warmup fills the whole step on the early stages, so their deferred
        pending activation ships on the first cooldown turn.
        """
        ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=6)
        ref_by_fqn = _reference_grads_by_fqn(ref_jg, ref_model, {"x": x, "y": y})
        models, scheds = _three_stage_1f1b()
        results, errors, alive = _run_threaded_1f1b(models, scheds, x, y)
        self.assertFalse(alive, "1F1B schedule deadlocked across stages")
        self.assertFalse(errors, f"stage raised: {errors}")
        _assert_threaded_grads_match(self, models, scheds, results, ref_by_fqn)

    def test_1f1b_frees_saved_activations_after_backward(self):
        """Test saved activations die once the NEXT microbatch's backward runs.

        On the last stage each backward must leave only its predecessor's
        per-microbatch loss alive (captured at forward time for the step
        reduction) — the schedule no longer holds every microbatch's
        activations until step end.
        """
        _, _, x, y = _tiny_lm_joint_graph(batch=8)
        models, scheds = _three_stage_1f1b()
        last = scheds[2]
        checks: List[Tuple[bool, bool]] = []
        # Weakrefs per backward turn: the free happens after _apply_backward
        # returns, so a turn can only verify its predecessor;
        # _finalize_step_outputs then verifies the final microbatch.
        turn_refs: Dict[int, List[Any]] = {}
        orig_backward = last._apply_backward
        orig_finalize = last._finalize_step_outputs

        def _check_refs(refs: List[Any]) -> Tuple[bool, bool]:
            """Report (loss alive, non-loss activations freed) for one turn."""
            return (
                refs[0]() is not None,
                all(ref is None or ref() is None for ref in refs[1:]),
            )

        def spy_backward(
            state: Sequence[Any],
            grad_in: Sequence[Any],
            fwd_outs: Sequence[Any],
            mb_index: int,
        ) -> Sequence[torch.Tensor]:
            """Check the previous microbatch was freed; record this one's refs."""
            turn = len(turn_refs)
            if turn > 0:
                checks.append(_check_refs(turn_refs[turn - 1]))
            # Non-tensor saved values (e.g. sym-size ints) cannot weakref and
            # cannot leak device memory.
            turn_refs[turn] = [
                weakref.ref(v) if isinstance(v, torch.Tensor) else None
                for v in fwd_outs
            ]
            return orig_backward(state, grad_in, fwd_outs, mb_index)

        def spy_finalize(
            num_microbatches: int, user_inputs: Sequence[Any]
        ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
            """Verify the final microbatch: loss alive, activations freed."""
            checks.append(_check_refs(turn_refs[len(turn_refs) - 1]))
            return orig_finalize(num_microbatches, user_inputs)

        last._apply_backward = spy_backward
        last._finalize_step_outputs = spy_finalize
        _, errors, alive = _run_threaded_1f1b(models, scheds, x, y)
        self.assertFalse(alive, "1F1B schedule deadlocked across stages")
        self.assertFalse(errors, f"stage raised: {errors}")
        self.assertEqual(len(checks), 4)
        for loss_alive, rest_dead in checks:
            self.assertTrue(loss_alive, "loss must stay alive for the step reduction")
            self.assertTrue(rest_dead, "saved activations must be freed")

    def test_1f1b_releases_boundary_send_buffers(self):
        """Test a middle stage's boundary sends drain before the step ends.

        Stage 1 ships its cut activation downstream and its boundary grads
        upstream; each turn's gradient receipt proves those transfers for the
        previous microbatch completed, so by turn ``i`` every microbatch up to
        ``i - 2`` — boundary AND saved values — must already be released, and
        everything must be gone by ``_finalize_step_outputs``.
        """
        _, _, x, y = _tiny_lm_joint_graph(batch=8)
        models, scheds = _three_stage_1f1b()
        mid = scheds[1]
        fwd_refs: Dict[int, List[Any]] = {}
        stale: List[Tuple[Any, ...]] = []
        turn_count = [0]
        orig_forward = mid._apply_forward
        orig_recv_grad = mid._recv_gradient
        orig_finalize = mid._finalize_step_outputs

        def _alive(refs: List[Any]) -> List[int]:
            """Indices of still-live tensor outputs (non-tensors never live)."""
            return [i for i, r in enumerate(refs) if r is not None and r() is not None]

        def spy_forward(
            state: Sequence[Any],
            act_in: Sequence[Any],
            owned_mb: Sequence[Any],
        ) -> Tuple[Any, ...]:
            """Weakref this microbatch's forward outputs (element 0 = boundary)."""
            out = orig_forward(state, act_in, owned_mb)
            fwd_refs[len(fwd_refs)] = [
                weakref.ref(v) if isinstance(v, torch.Tensor) else None for v in out
            ]
            return out

        def spy_recv_gradient(fwd_outs: Sequence[Any]) -> List[Any]:
            """At turn ``i`` microbatches 0..i-2 must be fully released."""
            turn = turn_count[0]
            turn_count[0] += 1
            for mb in range(turn - 1):
                alive = _alive(fwd_refs[mb])
                if alive:
                    stale.append(("turn", turn, mb, alive))
            return orig_recv_grad(fwd_outs)

        def spy_finalize(
            num_microbatches: int, user_inputs: Sequence[Any]
        ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
            """Everything must be released once the step drained."""
            for mb, refs in fwd_refs.items():
                alive = _alive(refs)
                if alive:
                    stale.append(("finalize", mb, alive))
            return orig_finalize(num_microbatches, user_inputs)

        mid._apply_forward = spy_forward
        mid._recv_gradient = spy_recv_gradient
        mid._finalize_step_outputs = spy_finalize
        results, errors, alive = _run_threaded_1f1b(models, scheds, x, y)
        self.assertFalse(alive, "1F1B schedule deadlocked across stages")
        self.assertFalse(errors, f"stage raised: {errors}")
        self.assertEqual(len(fwd_refs), 4)
        self.assertFalse(stale, f"buffers still held: {stale}")
        self.assertIsInstance(results[1][0], torch.Tensor)


def _two_by_two_vpp(
    microbatch_size: int,
) -> Tuple[Dict[int, nn.Module], Dict[int, Any]]:
    """Build two physical ranks x two virtual stages each (VPP degree 4)."""
    cfg = PassConfig(
        fsdp_enabled=False,
        pp_enabled=True,
        pp_degree=2,
        pp_chunks=2,
        pp_microbatch_size=microbatch_size,
        pp_schedule="vpp",
    )
    return _build_pp_stages(
        lambda: _tiny_lm_joint_graph(batch=microbatch_size)[0],
        _tiny_lm_stage_model,
        cfg,
        pp_degree=2,
    )


class TestVppSchedule(unittest.TestCase):
    """VPP installs interleaved schedules and matches non-PP gradients."""

    def test_installs_interleaved_with_loop_stage_mapping(self):
        """Test rank r owns virtual stages r, r + pp_degree, ..."""
        models, scheds = _two_by_two_vpp(microbatch_size=2)
        self.assertEqual(set(models), {0, 1})
        self.assertIsInstance(scheds[0], ScheduleInterleaved1F1B)
        self.assertIsInstance(scheds[1], ScheduleInterleaved1F1B)
        self.assertEqual(scheds[0].stage_indices, [0, 2])
        self.assertEqual(scheds[1].stage_indices, [1, 3])

    def test_vpp_gradient_dtypes_follow_virtual_stage_parameters(self) -> None:
        """Interleaved backward uses local virtual-stage order for heterogeneous storage."""
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_chunks=2,
            pp_microbatch_size=2, pp_schedule="vpp",
        )
        dtypes = {
            name: torch.float32 if name.startswith(("embed", "lin0")) else torch.bfloat16
            for name, _ in _tiny_lm_stage_model().named_parameters()
        }
        models, schedules = _build_pp_stages(
            lambda: _tiny_lm_joint_graph(batch=2)[0], _tiny_lm_stage_model, cfg,
            pass_kwargs={"pp_grad_dtypes": dtypes},
        )
        _, _, x, y = _tiny_lm_joint_graph(batch=8)
        results, errors, alive = _run_threaded_1f1b(models, schedules, x, y)
        self.assertFalse(alive)
        self.assertFalse(errors)
        for rank, model in models.items():
            actual = _stage_grads_by_fqn(model, results[rank][1:])
            self.assertEqual({name: grad.dtype for name, grad in actual.items()},
                             {name: dtypes[name] for name, _ in model.named_parameters()})

    def test_vpp_grads_match_full_batch_mean(self):
        """Test the four- and one-microbatch regimes against reference grads."""
        for batch in (8, 2):
            with self.subTest(batch=batch):
                ref_jg, ref_model, x, y = _tiny_lm_joint_graph(batch=batch)
                ref_by_fqn = _reference_grads_by_fqn(
                    ref_jg, ref_model, {"x": x, "y": y}
                )
                models, scheds = _two_by_two_vpp(microbatch_size=2)
                results, errors, alive = _run_threaded_1f1b(models, scheds, x, y)
                self.assertFalse(alive, "VPP schedule deadlocked across ranks")
                self.assertFalse(errors, f"stage raised: {errors}")
                _assert_threaded_grads_match(
                    self,
                    models,
                    scheds,
                    results,
                    ref_by_fqn,
                    schedule_cls=ScheduleInterleaved1F1B,
                )


class TestPpPassMicroListStub(unittest.TestCase):
    """Whole-step micro-list mode installs per-(field, microbatch) placeholders."""

    def test_micro_list_stub_placeholders_and_spec(self):
        """``pp_num_microbatches`` multiplies inputs and drops the pytree spec."""
        gm = _mini_llm_joint_graph()
        gm.user_inputs_spec = "traced-spec"
        cfg = PassConfig(
            fsdp_enabled=False, pp_enabled=True, pp_degree=2, pp_microbatch_size=1
        )
        with _patch_dist(world_size=2, rank=0):
            PpPass().run(
                gm, cfg, model=MiniLLM(), pp_num_microbatches=3
            )
        self.assertIsNone(gm.user_inputs_spec)
        # The graph carries two user inputs (x, y) x 3 microbatches, plus this
        # stage's state placeholders.
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        self.assertEqual(len(placeholders), gm.num_state_inputs + 6)
        self.assertEqual(gm.pp_schedule.num_microbatches, 3)


if __name__ == "__main__":
    unittest.main()
