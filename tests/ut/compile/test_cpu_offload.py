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
"""Unit tests for graph-mode activation swap.

Graph offload follows the eager ``activation_checkpoint.*.swap`` contract:
recompute, save, and swap targets are resolved together, swap regions stay
saved, the async chain mirrors eager's forward group offload / backward
prefetch, and the final swap group is skipped like ``SwapManager`` does.
"""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import fx, nn

from hyper_parallel.compile import GraphCompiler
from hyper_parallel.compile.pass_config import (
    PassConfig,
    build_pass_config_from_trainer_config,
)
from hyper_parallel.compile.passes import cpu_offload as offload_module
from hyper_parallel.compile.passes.activation_checkpoint import (
    ActivationCheckpointPass,
    _CheckpointScope,
    _ResolvedSwapTarget,
    prepare_activation_checkpoint,
)
from hyper_parallel.compile.passes.cpu_offload import (
    _group_backward_boundaries,
    apply_swap_offload,
)
from hyper_parallel.compile.passes.pipeline import PassPipeline
from hyper_parallel.compile.tracer.graph_tracer import (
    run_traced_graph,
    trace_model_graph,
)
from hyper_parallel.trainer.config.parallelism import (
    FullCheckpointConfig,
    FullExcludeRegionConfig,
)


class _Attention(nn.Module):
    """Small attention with saved q/k/v and softmax values."""

    def __init__(self, dim: int) -> None:
        """Create the three projections."""
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run scaled dot-product attention."""
        query = self.q(x)
        key = self.k(x)
        value = self.v(x)
        scores = torch.softmax(torch.bmm(query, key.transpose(-1, -2)), dim=-1)
        return torch.bmm(scores, value)


class _Block(nn.Module):
    """Transformer-like block with attention and an out-of-scope MLP."""

    def __init__(self, dim: int) -> None:
        """Create attention and the MLP."""
        super().__init__()
        self.self_attn = _Attention(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run attention then the residual MLP."""
        return self.mlp(self.self_attn(x)) + x


class _Model(nn.Module):
    """Repeated blocks exposing the ``self_attn`` swap marker."""

    def __init__(self, dim: int = 512, num_blocks: int = 2) -> None:
        """Register the repeated blocks."""
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(_Block(dim) for _ in range(num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run every block."""
        for layer in self.layers:
            x = layer(x)
        return x


class _ChannelsLastAttention(nn.Module):
    """Attention stand-in producing non-contiguous ``channels_last`` values."""

    def __init__(self) -> None:
        """Create the scalar parameter that keeps the graph differentiable."""
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Square a ``channels_last`` activation so backward saves it directly."""
        y = x.permute(0, 2, 3, 1).contiguous(memory_format=torch.channels_last)
        z = y * y * self.scale
        return z.permute(0, 3, 1, 2)


class _ChannelsLastBlock(nn.Module):
    """Residual block using the channels-last attention."""

    def __init__(self) -> None:
        """Register the attention module."""
        super().__init__()
        self.self_attn = _ChannelsLastAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the residual attention."""
        return self.self_attn(x) + x


class _ChannelsLastModel(nn.Module):
    """Repeated channels-last blocks exposing the swap marker."""

    def __init__(self, num_blocks: int = 2) -> None:
        """Register the repeated blocks."""
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(_ChannelsLastBlock() for _ in range(num_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run every block."""
        for layer in self.layers:
            x = layer(x)
        return x


def _train_fn(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return a scalar loss for tracing."""
    return model(x).float().pow(2).mean()


def _trace(model: nn.Module, x: torch.Tensor):
    """Trace the joint forward/backward graph."""
    return trace_model_graph(model, _train_fn, {"x": x})


def _fake_offload(tensor: torch.Tensor) -> torch.Tensor:
    """CPU-safe ``ao::offload`` stand-in."""
    return tensor.detach().to(device="cpu").clone()


def _fake_reload(tensor, device, original_size=None, original_stride=None):
    """CPU-safe ``ao::reload`` stand-in."""
    size = original_size if original_size is not None else list(tensor.shape)
    stride = original_stride if original_stride is not None else list(tensor.stride())
    return torch.empty_strided(
        tuple(size), tuple(stride), dtype=tensor.dtype, device=device
    ).copy_(tensor)


def _fake_wait(tensor, keepalive=None, last_use_of_storage=None):  # pylint: disable=unused-argument
    """CPU-safe ``ao::wait_tensor`` stand-in."""
    return tensor


def _fake_wait_free(tensor, keepalive=None, last_use_of_storage=None):  # pylint: disable=unused-argument
    """``ao::wait_tensor`` stand-in that frees the kept-alive storage."""
    if keepalive is not None:
        keepalive.untyped_storage().resize_(0)
    return tensor


def _patch_fake_ao(free_waits: bool = False):
    """Patch the helper onto CPU-safe stand-ins, independent of the torch build."""
    wait = _fake_wait_free if free_waits else _fake_wait
    return patch.multiple(
        offload_module,
        _AO_OFFLOAD=_fake_offload,
        _AO_RELOAD=_fake_reload,
        _AO_WAIT=wait,
        _AO_OPS=frozenset((_fake_offload, _fake_reload, wait)),
        _AO_AVAILABLE=True,
    )


def _ao_name(target):
    """Normalize real ``ao::`` overloads and CPU-safe stand-ins to a short name."""
    if target is _fake_offload or str(target) == "ao.offload.default":
        return "ao.offload"
    if target is _fake_reload or str(target) == "ao.reload.default":
        return "ao.reload"
    if (
        target in (_fake_wait, _fake_wait_free)
        or str(target) == "ao.wait_tensor.default"
    ):
        return "ao.wait"
    return None


def _ao_nodes(graph_module):
    """Return inserted ``ao.*`` nodes (real or stand-in) in graph order."""
    return [
        node
        for node in graph_module.graph.nodes
        if node.op == "call_function" and _ao_name(node.target) is not None
    ]


def _offload_sources(graph_module):
    """Return producer nodes wrapped by ``ao.offload``."""
    return [
        node.args[0]
        for node in _ao_nodes(graph_module)
        if _ao_name(node.target) == "ao.offload"
    ]


def _module_fqns(node):
    """Return every ``nn_module_stack`` FQN on ``node``."""
    return [fqn for fqn, _ in (node.meta.get("nn_module_stack") or {}).values()]


def _under(node, fqn: str) -> bool:
    """Whether ``node`` originated at or below ``fqn``."""
    return any(
        value == fqn or value.startswith(f"{fqn}.") for value in _module_fqns(node)
    )


def _run_pass(joint, model, config: PassConfig):
    """Run the combined activation-checkpoint + swap pass."""
    ActivationCheckpointPass().run(joint.graph_module, config, model=model)
    return joint.graph_module


def _selective_swap_config(layers=(0, 1), **kwargs) -> PassConfig:
    """Build a selective swap-only config for ``self_attn`` regions."""
    return PassConfig(
        fsdp_enabled=False,
        enable_overlap=False,
        ac_mode="selective",
        ac_selective_swap_regions=[("self_attn", list(layers))],
        **kwargs,
    )


class TestSwapConfig(unittest.TestCase):
    """PassConfig projects and validates the AC swap surface."""

    def test_defaults_disable_swap(self):
        """No swap targets means no graph offload."""
        config = PassConfig(ac_mode="off")
        self.assertIsNone(config.ac_swap_regions)
        self.assertIsNone(config.ac_selective_swap_regions)
        self.assertFalse(config.ac_full_group_swap)

    def test_swap_requires_active_ac_mode(self):
        """Swap targets are only valid with full/selective/hybrid AC."""
        with self.assertRaisesRegex(ValueError, "ac_mode"):
            PassConfig(ac_mode="off", ac_swap_regions=[("self_attn", [0])])

    def test_swap_conflicts_are_rejected(self):
        """Save/swap and recompute/swap target conflicts fail fast."""
        with self.assertRaisesRegex(ValueError, "conflict"):
            PassConfig(
                ac_mode="full",
                ac_swap_regions=[("self_attn", [0])],
                ac_save_regions=[("self_attn", [0])],
            )
        with self.assertRaisesRegex(ValueError, "conflict"):
            PassConfig(
                ac_mode="selective",
                ac_selective_recompute_regions=[("self_attn", [0])],
                ac_selective_swap_regions=[("self_attn", [0])],
            )

    def test_hybrid_cross_domain_overlap_is_rejected(self):
        """A hybrid module cannot be both full-swap and selective-recompute."""
        with self.assertRaisesRegex(ValueError, "overlap"):
            PassConfig(
                ac_mode="hybrid",
                ac_layer_indices=[0, 1],
                ac_swap_regions=[("self_attn", [0])],
                ac_selective_recompute_regions=[("self_attn", [0])],
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            PassConfig(
                ac_mode="hybrid",
                ac_layer_indices=[0, 1],
                ac_swap_regions=[("self_attn", [0])],
                ac_selective_recompute_regions=[("self_attn.q_proj", [0])],
            )

    def test_hybrid_disjoint_full_swap_and_selective_recompute_is_allowed(self):
        """Non-overlapping full-swap and selective-recompute targets are valid."""
        config = PassConfig(
            ac_mode="hybrid",
            ac_layer_indices=[0, 1],
            ac_swap_regions=[("self_attn", [0])],
            ac_selective_recompute_regions=[("fc1", [0])],
        )
        self.assertEqual(config.ac_swap_regions, [("self_attn", [0])])

    def test_hybrid_dual_domain_swap_projection(self):
        """Hybrid projects both full and selective swap into ordered groups."""
        model = _Model(dim=32, num_blocks=3)
        config = PassConfig(
            fsdp_enabled=False,
            enable_overlap=False,
            ac_mode="hybrid",
            ac_layer_indices=[0],
            ac_swap_regions=[("self_attn", [0])],
            ac_selective_swap_regions=[("self_attn", [2])],
        )
        scope = prepare_activation_checkpoint(model, config)
        self.assertEqual(scope.swap_group_order, ("full:0", "selective:2:self_attn"))
        self.assertEqual(set(scope.swap_domain_options), {"full", "selective"})
        self.assertEqual(
            scope.swap_fqns,
            frozenset({"layers.0.self_attn", "layers.2.self_attn"}),
        )

    def test_full_swap_outside_full_scope_raises(self):
        """A full swap region on a non-selected layer is rejected."""
        with self.assertRaisesRegex(ValueError, "outside the full recompute"):
            PassConfig(
                ac_mode="full",
                ac_layer_indices=[0],
                ac_swap_regions=[("self_attn", [1])],
            )

    def test_removed_legacy_swap_kwargs_are_rejected(self):
        """Removed attention-swap knobs no longer construct a PassConfig."""
        for kwargs in (
            {"activation_swap": "attention"},
            {"offload_budget_gb": 8.0},
            {"offload_prefetch_n_layers": 2},
        ):
            with self.assertRaises(TypeError):
                PassConfig(**kwargs)

    def test_pipeline_parallel_swap_is_rejected(self):
        """Graph swap does not support pipeline parallel yet."""
        with self.assertRaisesRegex(ValueError, "pipeline"):
            _selective_swap_config(pp_enabled=True)

    def test_group_swap_and_cpu_pool_options_are_accepted(self):
        """The config surface accepts eager options; the runtime downgrades them."""
        config = _selective_swap_config(ac_selective_group_swap=True)
        self.assertTrue(config.ac_selective_group_swap)
        config = _selective_swap_config(ac_selective_cpu_pool_mb=8)
        self.assertEqual(config.ac_selective_cpu_pool_mb, 8)

    def test_inert_swap_options_allow_pipeline_parallel(self):
        """Options without swap regions must not trip the swap+PP gate.

        The eager config defaults ``group_swap`` to True, so plain full/selective
        recompute would otherwise be rejected as graph swap under PP.
        """
        PassConfig(
            ac_mode="full",
            ac_layer_indices=[0, 1],
            ac_full_group_swap=True,
            pp_enabled=True,
        )
        PassConfig(
            ac_mode="selective",
            ac_selective_recompute_regions=[("self_attn", [0])],
            ac_selective_group_swap=True,
            pp_enabled=True,
        )


class TestPipelinePlacement(unittest.TestCase):
    """Swap is emitted by the AC pass, not by a separate pass."""

    def test_swap_only_selective_runs_ac_pass(self):
        """A swap-only selective config still schedules the AC pass."""
        names = [
            type(pass_obj).__name__
            for pass_obj in PassPipeline(_selective_swap_config()).build().passes
        ]
        self.assertIn("ActivationCheckpointPass", names)
        self.assertNotIn("CpuOffloadPass", names)


class TestSwapOffload(unittest.TestCase):
    """The combined pass offloads exactly the configured swap regions."""

    def setUp(self) -> None:
        """Patch CPU-safe ao stand-ins and trace a two-block model."""
        patcher = _patch_fake_ao()
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(0)
        self.model = _Model(dim=128, num_blocks=2)
        self.x = torch.randn(8, 16, 128)
        self.joint = _trace(self.model, self.x)

    def test_offloads_configured_region_and_skips_last_group(self):
        """Only the non-final swap group is offloaded, matching eager."""
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        sources = _offload_sources(gm)
        self.assertTrue(sources, "expected layer 0 attention activations to offload")
        self.assertTrue(
            all(_under(node, "layers.0.self_attn") for node in sources),
            "offloaded a tensor outside the configured layer-0 swap region",
        )
        self.assertFalse(
            any(_under(node, "layers.1.self_attn") for node in sources),
            "eager skips the final swap group; the graph pass must match",
        )

        counts = {}
        for node in _ao_nodes(gm):
            name = _ao_name(node.target)
            counts[name] = counts.get(name, 0) + 1
        self.assertEqual(counts.get("ao.offload"), counts.get("ao.reload"))
        self.assertEqual(counts.get("ao.offload") * 2, counts.get("ao.wait"))

    def test_reload_is_waited_before_use(self):
        """Each reload has a wait and each forward wait pins its last-use edge."""
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        for node in _ao_nodes(gm):
            if _ao_name(node.target) == "ao.reload":
                self.assertTrue(node.users)
                self.assertTrue(
                    all(_ao_name(user.target) == "ao.wait" for user in node.users),
                    f"reload {node.name} is not waited before use",
                )
        forward_waits = [
            node
            for node in _ao_nodes(gm)
            if _ao_name(node.target) == "ao.wait" and len(node.args) == 3
        ]
        self.assertTrue(forward_waits)
        for wait in forward_waits:
            self.assertIsNotNone(wait.args[2])

    def test_backward_boundaries_cover_groups_without_candidates(self):
        """Prefetch anchors exist even for a group with no offload candidate.

        The final eager swap group is skipped for offload but still has backward
        compute; the preceding group prefetches its reload at that boundary.
        """
        joint = _trace(self.model, self.x)
        gm = joint.graph_module
        targets = (
            _ResolvedSwapTarget("full", 0, "layers.0", -1, "", "layers.0", "full:0"),
            _ResolvedSwapTarget("full", 1, "layers.1", -1, "", "layers.1", "full:1"),
        )
        scope = _CheckpointScope(
            swap_targets=targets,
            swap_fqns=frozenset(target.module_fqn for target in targets),
            swap_group_order=("full:0", "full:1"),
        )
        order = {node: index for index, node in enumerate(gm.graph.nodes)}
        boundaries = _group_backward_boundaries(gm, scope, order)
        self.assertEqual(set(boundaries), {"full:0", "full:1"})
        for node in boundaries.values():
            self.assertTrue(node.meta.get("autograd_backward"))

    def test_reload_is_prefetched_before_next_group_backward(self):
        """A non-final group's reload lands at the next group's backward boundary.

        With two selective swap layers the final group is skipped, so layer 0's
        reloads must be prefetched before layer 1's backward compute rather than
        waited at layer 0's own first backward consumer.
        """
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        nodes = list(gm.graph.nodes)
        positions = {node: index for index, node in enumerate(nodes)}
        ao_nodes = set(_ao_nodes(gm))

        reloads = [node for node in ao_nodes if _ao_name(node.target) == "ao.reload"]
        self.assertTrue(reloads, "expected layer 0 activations to reload")

        first_layer0_bwd = min(
            positions[node]
            for node in nodes
            if node.op == "call_function"
            and node.meta.get("autograd_backward")
            and node not in ao_nodes
            and _under(node, "layers.0")
        )
        for reload in reloads:
            self.assertLess(
                positions[reload],
                first_layer0_bwd,
                "reload must be prefetched before the consuming group's backward",
            )

        # The reload block is contiguous and immediately precedes a layer-1
        # backward node, i.e. the next swap group's backward boundary.
        anchor = nodes[max(positions[reload] for reload in reloads) + 1]
        self.assertTrue(
            _under(anchor, "layers.1"),
            f"reloads should be prefetched at the next group's boundary, got "
            f"{anchor.name} ({_module_fqns(anchor)})",
        )

    def test_backward_wait_keeps_cpu_tensor_as_keepalive(self):
        """The backward wait passes the host tensor as keepalive so it frees.

        Upstream ``ao.wait_tensor`` frees its ``keepalive`` storage after the
        H2D copy; the reload wait must therefore keep the forward host tensor
        (the ``ao.wait`` result), not re-use it as ``last_use_of_storage``.
        """
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        backward_waits = [
            node
            for node in _ao_nodes(gm)
            if _ao_name(node.target) == "ao.wait" and len(node.args) == 2
        ]
        self.assertTrue(backward_waits, "expected reload waits")
        for wait in backward_waits:
            self.assertEqual(_ao_name(wait.args[0].target), "ao.reload")
            self.assertEqual(_ao_name(wait.args[1].target), "ao.wait")

    def test_non_contiguous_activation_restores_stride(self):
        """A channels-last activation offloads and reloads with its stride."""
        model = _ChannelsLastModel(num_blocks=2)
        x = torch.randn(2, 4, 3, 3)
        config = _selective_swap_config()

        reference = copy.deepcopy(model)
        reference_loss = _train_fn(reference, x)
        reference_loss.backward()
        expected_grads = {
            name: param.grad.clone() for name, param in reference.named_parameters()
        }

        joint = _trace(model, x)
        with _patch_fake_ao(free_waits=True):
            gm = _run_pass(joint, model, config)
            sources = _offload_sources(gm)
            self.assertTrue(
                any(not node.meta["val"].is_contiguous() for node in sources),
                "expected a non-contiguous channels_last activation to offload",
            )
            reload_strides = [
                node.args[3]
                for node in _ao_nodes(gm)
                if _ao_name(node.target) == "ao.reload"
            ]
            self.assertTrue(
                any(stride is not None for stride in reload_strides),
                "non-contiguous reload must replay the original stride",
            )
            loss, grads, _ = run_traced_graph(joint, model, {"x": x})

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )

    def test_selective_swap_does_not_recompute(self):
        """swap-only selective leaves recompute inactive."""
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        self.assertFalse(any(node.meta.get("ac_recomputed") for node in gm.graph.nodes))

    def test_full_swap_region_is_saved_and_not_recomputed(self):
        """Full mode keeps the swap region saved while it recomputes the block."""
        config = PassConfig(
            fsdp_enabled=False,
            enable_overlap=False,
            ac_mode="full",
            ac_layer_indices=[0, 1],
            ac_swap_regions=[("self_attn", [0, 1])],
        )
        gm = _run_pass(self.joint, self.model, config)
        self.assertTrue(
            any(
                node.meta.get("ac_recomputed") and _under(node, "layers.0.mlp")
                for node in gm.graph.nodes
            ),
            "full mode must still recompute the non-swap MLP",
        )
        self.assertFalse(
            any(
                node.meta.get("ac_recomputed") and _under(node, "layers.0.self_attn")
                for node in gm.graph.nodes
            ),
            "swap regions must not be duplicated for recompute",
        )
        self.assertTrue(_offload_sources(gm))

    def test_full_swap_with_recompute_is_numerically_exact(self):
        """Recompute duplicates downstream of a swap region read the reload."""
        config = PassConfig(
            fsdp_enabled=False,
            enable_overlap=False,
            ac_mode="full",
            ac_layer_indices=[0, 1],
            ac_swap_regions=[("self_attn", [0, 1])],
        )
        reference = copy.deepcopy(self.model)
        reference_loss = _train_fn(reference, self.x)
        reference_loss.backward()
        expected_grads = {
            name: param.grad.clone() for name, param in reference.named_parameters()
        }

        with _patch_fake_ao(free_waits=True):
            _run_pass(self.joint, self.model, config)
            loss, grads, _ = run_traced_graph(self.joint, self.model, {"x": self.x})

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(self.model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )

    def test_group_swap_and_cpu_pool_downgrade_with_warning(self):
        """Eager-only options downgrade to per-tensor transfers, not a failure."""
        for kwargs, needle in (
            ({"ac_selective_group_swap": True}, "group_swap"),
            ({"ac_selective_cpu_pool_mb": 8}, "cpu_pool"),
        ):
            with self.subTest(kwargs=kwargs):
                joint = _trace(self.model, self.x)
                with self.assertLogs(
                    "hyper_parallel.compile.passes.cpu_offload", level="WARNING"
                ) as logs:
                    gm = _run_pass(joint, self.model, _selective_swap_config(**kwargs))
                self.assertTrue(
                    any(needle in message for message in logs.output),
                    f"expected a {needle} downgrade warning, got {logs.output}",
                )
                self.assertTrue(_offload_sources(gm))

    def test_trainer_default_group_swap_downgrades(self):
        """The trainer path carries eager's default ``group_swap=True`` as a warning."""
        activation_checkpoint = SimpleNamespace(
            mode="full",
            full=FullCheckpointConfig(
                recompute_layer=[0, 1],
                exclude_region=FullExcludeRegionConfig(swap={"self_attn": [0, 1]}),
            ),
            selective=None,
            swap_inputs=False,
            allow_cache_entry_mutation=False,
        )
        trainer_config = SimpleNamespace(
            fsdp_config=SimpleNamespace(dp_shard_size=1, edp_shard_size=1),
            activation_checkpoint=activation_checkpoint,
        )
        config = build_pass_config_from_trainer_config(trainer_config)
        self.assertTrue(config.ac_full_group_swap)
        joint = _trace(self.model, self.x)
        with self.assertLogs(
            "hyper_parallel.compile.passes.cpu_offload", level="WARNING"
        ) as logs:
            gm = _run_pass(joint, self.model, config)
        self.assertTrue(any("group_swap" in message for message in logs.output))
        self.assertTrue(_offload_sources(gm))

    def test_unavailable_ao_ops_raise(self):
        """Requesting swap without the ``ao::`` ops fails loudly."""
        with patch.object(offload_module, "_AO_AVAILABLE", False):
            with self.assertRaisesRegex(RuntimeError, "offload_ops"):
                apply_swap_offload(
                    self.joint.graph_module,
                    _selective_swap_config(),
                    SimpleNamespace(
                        swap_targets=(object(),),
                        swap_group_order=("g0", "g1"),
                        swap_domain_options={},
                    ),
                )

    def test_dynamic_shapes_are_supported(self):
        """Dynamic trace keeps symbolic sizes out of the reload args."""
        torch._dynamo.mark_dynamic(self.x, [0, 1])
        dynamic_joint = trace_model_graph(self.model, _train_fn, {"x": self.x}, dynamic=True)
        guards_before = len(dynamic_joint.input_guards.shape_env.guards)
        gm = _run_pass(dynamic_joint, self.model, _selective_swap_config())
        self.assertGreater(len(_offload_sources(gm)), 0)
        self.assertEqual(
            len(dynamic_joint.input_guards.shape_env.guards),
            guards_before,
            "activation swap must not specialize the dynamic graph with a guard",
        )
        for node in _ao_nodes(gm):
            if _ao_name(node.target) == "ao.reload":
                self.assertIsNone(node.args[2])
                self.assertIsNone(node.args[3])

        x_smaller = torch.randn(4, 16, 128)
        reference = copy.deepcopy(self.model)
        reference_loss = _train_fn(reference, x_smaller)
        reference_loss.backward()
        expected_grads = {
            name: param.grad.clone() for name, param in reference.named_parameters()
        }
        dynamic_joint.input_guards.refresh()
        dynamic_joint.input_guards.validate([x_smaller])
        loss, grads, _ = run_traced_graph(dynamic_joint, self.model, {"x": x_smaller})
        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(self.model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )

    def test_numerical_parity_and_storage_free(self):
        """Reload + freeing waits preserve loss and gradients."""
        reference = copy.deepcopy(self.model)
        reference_loss = _train_fn(reference, self.x)
        reference_loss.backward()
        expected_grads = {
            name: param.grad.clone() for name, param in reference.named_parameters()
        }

        with _patch_fake_ao(free_waits=True):
            _run_pass(self.joint, self.model, _selective_swap_config())
            loss, grads, _ = run_traced_graph(self.joint, self.model, {"x": self.x})

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(self.model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )

    def test_graph_compiler_integration(self):
        """``GraphCompiler`` routes the model through the AC swap pass."""
        reference = copy.deepcopy(self.model)
        reference_loss = _train_fn(reference, self.x)

        with _patch_fake_ao():
            compiler = GraphCompiler(
                self.model,
                _train_fn,
                pass_config=_selective_swap_config(),
                device=torch.device("cpu"),
            )
            loss, _ = compiler.forward_backward(x=self.x)
            offloaded = any(
                node.target is _fake_offload
                for node in compiler._joint_graph.graph_module.graph.nodes
            )

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        self.assertTrue(offloaded)


class TestInPlaceWriteSafety(unittest.TestCase):
    """In-place writes with no tensor return must still poison their storage."""

    @staticmethod
    def _mutating_model(dim: int = 128) -> nn.Module:
        """Build a two-block model whose attention mutates a saved activation."""

        class _MutatingAttention(nn.Module):
            """Mutate a large activation through ``_foreach_add_`` (returns ``()``)."""

            def __init__(self) -> None:
                """Create the elementwise scale."""
                super().__init__()
                self.weight = nn.Parameter(torch.full((dim,), 0.7))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Read the activation through an alias after mutating it."""
                hidden = x * self.weight
                view = hidden.view_as(hidden)
                torch._foreach_add_([hidden], 0.5)
                return view.sin().square()

        class _MutatingBlock(nn.Module):
            """Block exposing the ``self_attn`` marker."""

            def __init__(self) -> None:
                """Register the mutating attention."""
                super().__init__()
                self.self_attn = _MutatingAttention()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Run the mutating attention."""
                return self.self_attn(x)

        class _MutatingModel(nn.Module):
            """Two blocks so the first swap group is actually offloaded."""

            def __init__(self) -> None:
                """Register the repeated blocks."""
                super().__init__()
                self.gradient_checkpointing = False
                self.layers = nn.ModuleList(_MutatingBlock() for _ in range(2))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """Run every block."""
                for layer in self.layers:
                    x = layer(x)
                return x

        return _MutatingModel()

    def test_foreach_write_without_return_is_not_offloaded(self):
        """Schema write args skip offload even when the op returns no tensor."""
        torch.manual_seed(0)
        model = self._mutating_model()
        x = torch.randn(8, 16, 128)
        joint = _trace(model, x)
        graph = joint.graph_module.graph
        order = {node: index for index, node in enumerate(graph.nodes)}

        write = next(
            (
                node
                for node in graph.nodes
                if node.op == "call_function"
                and node.target is torch.ops.aten._foreach_add_.Scalar
            ),
            None,
        )
        if write is None:
            self.skipTest("this torch build decomposes the foreach in-place add")
        self.assertIsNone(write.meta.get("val"))
        producer = next(
            node
            for node in graph.nodes
            if node.op == "call_function"
            and node.target is torch.ops.aten.mul.Tensor
            and not node.meta.get("autograd_backward", False)
            and _under(node, "layers.0.self_attn")
        )

        with _patch_fake_ao():
            storage = offload_module._StorageIndex.build(graph, order)
            self.assertIn(
                offload_module._storage_key(producer.meta["val"]),
                storage.unsafe,
                "storage written by the no-return foreach op must be unsafe",
            )
            gm = _run_pass(joint, model, _selective_swap_config())
            sources = _offload_sources(gm)
            self.assertTrue(sources)
            self.assertNotIn(producer, sources)

            reference = copy.deepcopy(model)
            reference_loss = _train_fn(reference, x)
            reference_loss.backward()
            expected_grads = {
                name: param.grad.clone() for name, param in reference.named_parameters()
            }
            loss, grads, _ = run_traced_graph(joint, model, {"x": x})

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )


class TestWriteDetectionFallbacks(unittest.TestCase):
    """Unprovable writes must fall back to marking every tensor argument."""

    @staticmethod
    def _placeholder(graph, name, shape=(4, 4)):
        """Create a tensor placeholder carrying a fake value."""
        node = graph.placeholder(name)
        node.meta["val"] = torch.empty(*shape)
        return node

    def test_unstable_storage_identity_is_unknown(self):
        """A storage without ``_cdata`` yields ``None`` instead of ``id()``."""

        class _StorageWithoutCData:
            """Storage stand-in missing the stable ``_cdata`` handle."""

        class _ValueWithoutCData:
            """Tensor stand-in returning the unstable storage."""

            def untyped_storage(self) -> object:
                """Return a storage object without ``_cdata``."""
                return _StorageWithoutCData()

        self.assertIsNone(offload_module._storage_key(_ValueWithoutCData()))

    def test_node_without_schema_marks_tensor_arguments(self):
        """A schema-less callable cannot be proven pure, so args are unsafe."""
        graph = fx.Graph()
        x = self._placeholder(graph, "x")

        def unknown(*args: object) -> None:  # pylint: disable=unused-argument
            """Schema-less callable stand-in with unknown in-place effects."""

        node = graph.call_function(unknown, args=(x,))
        self.assertEqual(
            offload_module._written_storage_keys(node),
            [offload_module._storage_key(x.meta["val"])],
        )

    def test_unresolved_write_argument_falls_back_to_tensor_arguments(self):
        """An out-of-range write position marks every tensor argument."""
        graph = fx.Graph()
        read = self._placeholder(graph, "read")

        def mutating(*args: object) -> None:  # pylint: disable=unused-argument
            """Callable carrying a schema whose write position cannot resolve."""

        mutating._schema = SimpleNamespace(
            is_mutable=True,
            arguments=[
                SimpleNamespace(name="read", kwarg_only=False, alias_info=None),
                SimpleNamespace(
                    name="write",
                    kwarg_only=False,
                    alias_info=SimpleNamespace(is_write=True),
                ),
            ],
        )
        node = graph.call_function(mutating, args=(read,))
        self.assertEqual(
            offload_module._written_storage_keys(node),
            [offload_module._storage_key(read.meta["val"])],
        )


class TestOffloadOrderingSafety(unittest.TestCase):
    """Storage-free ordering must survive reordering passes."""

    def test_multi_output_last_use_is_skipped(self):
        """A tuple-valued last forward consumer has no tensor edge; skip it."""
        graph = fx.Graph()
        x = graph.placeholder("x")
        producer = graph.call_function(torch.ops.aten.relu.default, (x,))
        backward = graph.call_function(torch.ops.aten.mul.Tensor, (producer, x))
        backward.meta["autograd_backward"] = True
        tuple_consumer = graph.call_function(torch.ops.aten.max.dim, (producer, 0))
        tuple_consumer.meta["val"] = (object(), object())
        graph.output((tuple_consumer, backward))
        fx.GraphModule(torch.nn.Module(), graph)

        order = {node: index for index, node in enumerate(graph.nodes)}
        self.assertIsNone(
            offload_module._collect_offload_info(producer, order),
            "candidate whose last forward consumer returns a tuple must be skipped",
        )


class _AliasAttention(nn.Module):
    """Attention-like module with a full-size ``_unsafe_view`` alias of a base."""

    def __init__(self, dim: int = 128) -> None:
        """Create the two branch weights."""
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(dim, dim))
        self.w2 = nn.Parameter(torch.randn(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use the base and its alias in separate, independently-live branches."""
        base = torch.relu(x)
        alias = torch.ops.aten._unsafe_view.default(base, [x.shape[0], x.shape[1]])
        return (base * self.w1) + (alias * self.w2)


class _AliasBlock(nn.Module):
    """Block exposing the alias attention as ``self_attn``."""

    def __init__(self, dim: int = 128) -> None:
        """Register the attention module."""
        super().__init__()
        self.self_attn = _AliasAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the attention module."""
        return self.self_attn(x)


class _AliasModel(nn.Module):
    """Two alias blocks so the first swap group is offloaded."""

    def __init__(self, dim: int = 128) -> None:
        """Register the repeated alias blocks."""
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(_AliasBlock(dim) for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run every block."""
        for layer in self.layers:
            x = layer(x)
        return x


class TestStorageAliasing(unittest.TestCase):
    """A full-size ``_unsafe_view`` must share one offload and one lifetime."""

    def setUp(self) -> None:
        """Patch CPU-safe ao stand-ins and trace an aliasing graph."""
        patcher = _patch_fake_ao()
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(0)
        self.model = _AliasModel()
        self.x = torch.randn(128, 128)
        self.joint = _trace(self.model, self.x)

    def test_alias_is_not_a_second_offload(self):
        """Only the storage owner is offloaded, not its ``_unsafe_view`` alias."""
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        sources = [
            node.args[0]
            for node in _ao_nodes(gm)
            if _ao_name(node.target) == "ao.offload"
        ]
        targets = [str(node.target) for node in sources]
        self.assertEqual(targets.count("aten.relu.default"), 1)
        self.assertNotIn("aten._unsafe_view.default", targets)

    def test_wait_after_every_alias_forward_read(self):
        """The shared-storage free must come after both forward branches."""
        gm = _run_pass(self.joint, self.model, _selective_swap_config())
        order = {node: index for index, node in enumerate(gm.graph.nodes)}
        forward_muls = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and str(node.target) == "aten.mul.Tensor"
            and not node.meta.get("autograd_backward")
            and _under(node, "layers.0.self_attn")
        ]
        self.assertEqual(len(forward_muls), 2)
        last_read = max(order[node] for node in forward_muls)
        waits = [
            node
            for node in _ao_nodes(gm)
            if _ao_name(node.target) == "ao.wait" and len(node.args) == 3
        ]
        self.assertTrue(waits)
        for wait in waits:
            self.assertGreater(
                order[wait], last_read, "forward wait frees storage before alias read"
            )

    def test_freeing_wait_keeps_loss_and_grads(self):
        """Wait that frees storage still yields eager-identical loss/grads."""
        reference = copy.deepcopy(self.model)
        reference_loss = _train_fn(reference, self.x)
        reference_loss.backward()
        expected_grads = {
            name: param.grad.clone() for name, param in reference.named_parameters()
        }

        with _patch_fake_ao(free_waits=True):
            _run_pass(self.joint, self.model, _selective_swap_config())
            loss, grads, _ = run_traced_graph(self.joint, self.model, {"x": self.x})

        self.assertLess((loss - reference_loss).abs().item(), 1e-6)
        actual_grads = dict(zip(dict(self.model.named_parameters()), grads))
        for name, expected in expected_grads.items():
            torch.testing.assert_close(
                actual_grads[name], expected, rtol=1e-5, atol=1e-6
            )


class TestCollectiveClassification(unittest.TestCase):
    """Functional collectives stay on device in both launch namespaces."""

    @staticmethod
    def _node(namespace):
        """Build a node-like object carrying only a target namespace."""
        return SimpleNamespace(target=SimpleNamespace(namespace=namespace))

    def test_collective_namespaces_are_excluded(self):
        """Both functional namespaces are collectives; ``aten`` is not."""
        for namespace in ("_c10d_functional", "_c10d_functional_autograd"):
            with self.subTest(namespace=namespace):
                self.assertTrue(
                    offload_module._is_collective_or_wait(self._node(namespace))
                )
        self.assertFalse(offload_module._is_collective_or_wait(self._node("aten")))


class TestViewChain(unittest.TestCase):
    """Only views read in backward are replayed onto the reloaded tensor."""

    @staticmethod
    def _graph():
        """Build a base tensor with one backward-read and one forward-only view."""
        graph = fx.Graph()
        x = graph.placeholder("x")
        tensor = graph.call_function(torch.ops.aten.relu.default, (x,))
        read_in_bwd = graph.call_function(torch.ops.aten.t.default, (tensor,))
        forward_only = graph.call_function(torch.ops.aten.t.default, (tensor,))
        forward_use = graph.call_function(torch.ops.aten.clone.default, (forward_only,))
        backward_use = graph.call_function(torch.ops.aten.mul.Tensor, (read_in_bwd, x))
        backward_use.meta["autograd_backward"] = True
        graph.output((forward_use, backward_use))
        return (
            fx.GraphModule(torch.nn.Module(), graph),
            tensor,
            read_in_bwd,
            forward_only,
            backward_use,
        )

    def test_forward_only_view_is_not_replayed(self):
        """Lifetime keeps every view; replay only the backward-read one."""
        _, tensor, read_in_bwd, forward_only, backward_use = self._graph()
        lifetime_views, replay_views, redirects = offload_module._view_chain(tensor)
        self.assertCountEqual(lifetime_views, [read_in_bwd, forward_only])
        self.assertEqual(replay_views, [read_in_bwd])
        self.assertEqual(redirects, [(read_in_bwd, backward_use)])


if __name__ == "__main__":
    unittest.main()
