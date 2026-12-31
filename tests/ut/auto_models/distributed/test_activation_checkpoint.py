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
"""Unit tests for the replacement activation-checkpoint runtime."""

import copy
import unittest
import warnings
from unittest.mock import Mock, call, patch

import torch
from torch import Tensor, nn

from hyper_parallel.core.activation_memory import (
    CheckpointExcludeWrapper,
    CheckpointWrapper,
    SwapManager,
    SwapWrapper,
)
from hyper_parallel.core.activation_memory import checkpoint_wrapper as real_checkpoint_wrapper
from hyper_parallel.distributed.activation_checkpoint import (
    _apply_activation_checkpointing,
    _find_transformer_block_modules,
    find_transformer_layer_container_infos,
)
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.trainer.config.parallelism import (
    ActivationCheckpointConfig,
    FullCheckpointConfig,
    FullExcludeRegionConfig,
    SelectiveCheckpointConfig,
)

_ACTIVATION_CHECKPOINT_MODULE = "hyper_parallel.distributed.activation_checkpoint"


class _Block(nn.Module):
    """Minimal transformer block with ordered child modules."""

    def __init__(self) -> None:
        """Create independently wrappable submodules."""
        super().__init__()
        self.module_a = nn.Linear(2, 2)
        self.module_b = nn.Linear(2, 2)
        self.value = 1

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply children in registration order."""
        return self.module_b(self.module_a(inputs))


class _Owner(nn.Module):
    """HF-style owner with an arbitrary repeated-block container name."""

    gradient_checkpointing = False

    def __init__(self, keys: tuple[str, ...] = ("2", "7", "9", "11")) -> None:
        """Create non-contiguous registered block keys."""
        super().__init__()
        self.decoder = nn.ModuleDict({key: _Block() for key in keys})

    def forward(self, inputs: Tensor) -> Tensor:
        """Apply every block in registration order."""
        for block in self.decoder.values():
            inputs = block(inputs)
        return inputs


class _StemHeadOwner(nn.Module):
    """HF-style owner mixing decoder layers with ordinary sequential branches."""

    gradient_checkpointing = False

    def __init__(self) -> None:
        """Register a stem before decoder layers and a head after them."""
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(2, 2), nn.ReLU())
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.head = nn.Sequential(nn.LayerNorm(2), nn.Linear(2, 2))


class _VisionOwner(nn.Module):
    """Vision owner exposing an explicit repeated-block container."""

    gradient_checkpointing = False

    def __init__(self) -> None:
        """Create a pair of discoverable vision blocks."""
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])


class _Aligner(nn.Module):
    """Ordinary two-stage projection that must not enter layer numbering."""

    def __init__(self) -> None:
        """Create homogeneous children with distinct forward roles."""
        super().__init__()
        self.w1 = nn.Linear(2, 2)
        self.w2 = nn.Linear(2, 2)


class _VlmOwner(nn.Module):
    """HF-style multimodal owner with decoder, vision, and aligner branches."""

    gradient_checkpointing = False

    def __init__(self) -> None:
        """Register nested vision blocks before a later root-level container."""
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.vision = _VisionOwner()
        self.aligner = _Aligner()
        self.output_layers = nn.ModuleList([_Block()])


class _Model(nn.Module):
    """Model exposing one marked transformer owner."""

    def __init__(self) -> None:
        """Create the marked owner."""
        super().__init__()
        self.tower = _Owner()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(8, 2)
        self.lm_head = nn.Linear(2, 8, bias=False)
        self.gradient_checkpointing_disable_calls = 0

    def gradient_checkpointing_disable(self) -> None:
        """Disable the fixture's HuggingFace-style native checkpointing."""
        self.gradient_checkpointing_disable_calls += 1
        self.tower.gradient_checkpointing = False

    def forward(self, inputs: Tensor) -> Tensor:
        """Delegate to the marked owner."""
        return self.tower(inputs)


class _UnmarkedModel(nn.Module):
    """Repeated layers without the structural discovery marker."""

    def __init__(self) -> None:
        """Create an unmarked repeated container."""
        super().__init__()
        self.layers = nn.ModuleList([_Block(), _Block()])
        self.embed_tokens = nn.Embedding(8, 2)
        self.lm_head = nn.Linear(2, 8, bias=False)
        self.gradient_checkpointing_disable_calls = 0

    def gradient_checkpointing_disable(self) -> None:
        """Record an unexpected native-checkpoint disable call."""
        self.gradient_checkpointing_disable_calls += 1

    def forward(self, input_ids: Tensor) -> Tensor:
        """Run model-level modules without a discoverable transformer owner."""
        return self.lm_head(self.embed_tokens(input_ids))


class ActivationCheckpointRuntimeTest(unittest.TestCase):
    """Validate model discovery, wrapper installation, resources, and rollback."""

    def setUp(self) -> None:
        """Reset the process-wide swap manager before each test."""
        SwapManager._instance = None  # pylint: disable=protected-access

    def tearDown(self) -> None:
        """Reset the process-wide swap manager after each test."""
        SwapManager._instance = None  # pylint: disable=protected-access

    def test_discovery_uses_marker_and_registration_order(self) -> None:
        """Arbitrary container names and keys should retain stable numbering."""
        model = _Model()
        blocks, _ = _find_transformer_block_modules(model)
        containers = find_transformer_layer_container_infos(model)

        self.assertEqual(
            [block.fqn for block in blocks],
            [
                "tower.decoder.2",
                "tower.decoder.7",
                "tower.decoder.9",
                "tower.decoder.11",
            ],
        )
        self.assertEqual([container.path for container in containers], ["tower.decoder"])

    def test_adapter_excludes_only_declared_container_instances(self) -> None:
        """Feature: Model-owned container exclusions.

        Description: Exclude a container between two identical block collections before numbering.
        Expectation: Only the declared container is skipped, with no change to the model or its siblings.
        """
        owner = _Owner(keys=("first",))
        owner.auxiliary = nn.ModuleList([_Block()])
        owner.tail = nn.ModuleList([_Block()])
        provider = Mock(return_value=(owner.auxiliary,))
        owner._hp_model_adapter_spec = ModelAdapterSpec(
            architecture="TestModel", model_type="test", activation_checkpoint_excluded_containers=provider,
        )
        blocks, ids = _find_transformer_block_modules(owner)
        provider.assert_called_once_with(owner)
        self.assertEqual([block.fqn for block in blocks], ["decoder.first", "tail.0"])
        self.assertEqual(ids, {id(owner.decoder["first"]), id(owner.tail[0])})
        self.assertEqual(len(owner.auxiliary), 1)

    def test_invalid_excluded_containers_are_rejected_before_installation(self) -> None:
        """Feature: Validate the model adapter's layer discovery contract.

        Description: Supply container names in place of module instances.
        Expectation: Discovery reports the provider error before installing any wrappers.
        """
        owner = _Owner(keys=("first",))
        owner._hp_model_adapter_spec = ModelAdapterSpec(
            architecture="TestModel", model_type="test",
            activation_checkpoint_excluded_containers=lambda _: ("decoder",),
        )
        with self.assertRaisesRegex(TypeError, "activation_checkpoint_excluded_containers"):
            _apply_activation_checkpointing(owner, ActivationCheckpointConfig(mode="full"))
        self.assertIsInstance(owner.decoder["first"], _Block)

    def test_discovery_skips_heterogeneous_sequential_stem_and_head(self) -> None:
        """Ordinary sequential branches should not enter global layer numbering."""
        model = _StemHeadOwner()

        blocks, _ = _find_transformer_block_modules(model)
        containers = find_transformer_layer_container_infos(model)

        self.assertEqual([block.fqn for block in blocks], ["layers.0", "layers.1"])
        self.assertEqual([container.path for container in containers], ["layers"])

    def test_discovery_skips_homogeneous_plain_module_branches(self) -> None:
        """Depth-first discovery should enter vision before later root containers."""
        model = _VlmOwner()

        blocks, _ = _find_transformer_block_modules(model)
        containers = find_transformer_layer_container_infos(model)

        self.assertEqual(
            [block.fqn for block in blocks],
            [
                "layers.0",
                "layers.1",
                "vision.blocks.0",
                "vision.blocks.1",
                "output_layers.0",
            ],
        )
        self.assertEqual(
            [container.path for container in containers],
            ["layers", "vision.blocks", "output_layers"],
        )

    def test_full_checkpoint_does_not_wrap_sequential_stem_or_head(self) -> None:
        """Layer zero should select the first decoder block without touching branches."""
        model = _StemHeadOwner()
        stem_modules = tuple(model.stem.children())
        head_modules = tuple(model.head.children())
        first, second = model.layers
        config = ActivationCheckpointConfig(mode="full", full=FullCheckpointConfig(recompute_layer=[0]))

        _apply_activation_checkpointing(model, config)

        self.assertIsInstance(model.layers[0], CheckpointWrapper)
        self.assertIs(model.layers[0]._wrapped_module, first)
        self.assertIs(model.layers[1], second)
        self.assertEqual(tuple(model.stem.children()), stem_modules)
        self.assertEqual(tuple(model.head.children()), head_modules)

    def test_full_without_subconfig_wraps_all_discovered_layers(self) -> None:
        """Minimal full mode should checkpoint every layer across all discovered containers."""
        model = _VlmOwner()
        aligner_modules = tuple(model.aligner.children())

        result = _apply_activation_checkpointing(model, ActivationCheckpointConfig(mode="full"))

        self.assertIs(result, model)
        containers = (model.layers, model.vision.blocks, model.output_layers)
        wrapped_layers = [layer for container in containers for layer in container]
        self.assertEqual(len(wrapped_layers), 5)
        self.assertTrue(all(isinstance(layer, CheckpointWrapper) for layer in wrapped_layers))
        self.assertEqual(tuple(model.aligner.children()), aligner_modules)

    def test_discovery_preserves_homogeneous_sequential_blocks(self) -> None:
        """Empty, single-layer, and partially wrapped sequences retain their behavior."""
        for layer_count in (0, 1, 2):
            for wrapped_count in range(layer_count + 1):
                with self.subTest(layer_count=layer_count, wrapped_count=wrapped_count):
                    owner = _Owner()
                    layers = [_Block() for _ in range(layer_count)]
                    for index in range(wrapped_count):
                        layers[index] = real_checkpoint_wrapper(layers[index])
                    owner.decoder = nn.Sequential(*layers)

                    blocks, _ = _find_transformer_block_modules(owner)

                    self.assertEqual([block.fqn for block in blocks], [f"decoder.{i}" for i in range(layer_count)])

    def test_discovery_rejects_heterogeneous_sequential_wrapped_blocks(self) -> None:
        """Checkpoint wrappers must not hide differing underlying child types."""
        for wrapped_count in (0, 1, 2):
            with self.subTest(wrapped_count=wrapped_count):
                owner = _Owner()
                layers = [nn.Linear(2, 2), nn.ReLU()]
                for index in range(wrapped_count):
                    layers[index] = real_checkpoint_wrapper(layers[index])
                owner.decoder = nn.Sequential(*layers)

                blocks, _ = _find_transformer_block_modules(owner)

                self.assertEqual(blocks, [])

    def test_discovery_preserves_heterogeneous_module_list_and_dict(self) -> None:
        """Explicit list and dictionary containers still permit differing block types."""
        for container in (
            nn.ModuleList([_Block(), nn.Sequential(nn.Linear(2, 2), nn.ReLU())]),
            nn.ModuleDict({"2": _Block(), "7": nn.Sequential(nn.Linear(2, 2), nn.ReLU())}),
        ):
            with self.subTest(container_type=type(container).__name__):
                owner = _Owner()
                owner.decoder = container

                blocks, _ = _find_transformer_block_modules(owner)

                self.assertEqual(
                    [block.fqn for block in blocks],
                    [f"decoder.{key}" for key, _ in container.named_children()],
                )

    def test_hybrid_installs_exact_wrappers_and_independent_pools(self) -> None:
        """Hybrid mode should preserve wrappers, pool settings, and chain order."""
        model = _Model()
        config = ActivationCheckpointConfig(
            mode="hybrid",
            full=FullCheckpointConfig(
                recompute_layer=["0-1"],
                exclude_region=FullExcludeRegionConfig(
                    save={"module_a": [0]},
                    swap={"group_swap": False, "cpu_pool": 2, "module_b": ["0-1"]},
                ),
            ),
            selective=SelectiveCheckpointConfig(
                recompute=[
                    {"module_a": [2]},
                    "model.embed_tokens",
                    "lm_head",
                ],
                swap={"group_swap": True, "cpu_pool": 2, "module_b": [3]},
            ),
        )

        with patch(
            f"{_ACTIVATION_CHECKPOINT_MODULE}.SwapManager.set_forward_prefetch_layer",
            autospec=True,
        ) as set_prefetch:
            result = _apply_activation_checkpointing(model, config)

        self.assertIs(result, model)
        layer0, layer1, layer2, layer3 = model.tower.decoder.values()
        self.assertIsInstance(layer0, CheckpointWrapper)
        self.assertIsInstance(layer1, CheckpointWrapper)
        self.assertIsInstance(layer0._wrapped_module.module_a, CheckpointExcludeWrapper)
        self.assertFalse(layer0._wrapped_module.module_a.swap)
        self.assertIsInstance(layer0._wrapped_module.module_b, CheckpointExcludeWrapper)
        self.assertTrue(layer0._wrapped_module.module_b.swap)
        self.assertIsInstance(layer2.module_a, CheckpointWrapper)
        self.assertIsInstance(layer3.module_b, SwapWrapper)
        self.assertTrue(layer3.module_b.group_swap)
        self.assertIsInstance(model.model.embed_tokens, CheckpointWrapper)
        self.assertIsInstance(model.lm_head, CheckpointWrapper)

        full_pool = layer0._wrapped_module.module_b.cpu_pool
        selective_pool = layer3.module_b.cpu_pool
        self.assertEqual(full_pool.max_host_bytes, 2 * 1024 * 1024)
        self.assertEqual(selective_pool.max_host_bytes, 2 * 1024 * 1024)
        self.assertIsNot(full_pool, selective_pool)
        self.assertIs(layer1._wrapped_module.module_b.cpu_pool, full_pool)

        self.assertEqual(set_prefetch.call_count, 2)
        self.assertEqual(
            [item.args[1:] for item in set_prefetch.call_args_list],
            [(layer0, layer1), (layer1, layer3)],
        )

    def test_null_pool_is_forwarded_as_none(self) -> None:
        """Missing pool settings should not allocate a pinned-memory pool."""
        model = _Model()
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                swap={"module_b": ["0-1"]},
            ),
        )

        _apply_activation_checkpointing(model, config)

        first, second, _, _ = model.tower.decoder.values()
        self.assertIsInstance(first.module_b, SwapWrapper)
        self.assertIsNone(first.module_b.cpu_pool)
        self.assertIsNone(second.module_b.cpu_pool)
        self.assertTrue(first.module_b.group_swap)
        self.assertEqual(SwapManager().active_group_count(), 3)

    def test_swap_group_chain_for_each_swap_source(self) -> None:
        """Feature: Swap-group chain prefetch for all three swap sources.

        Description: Run sparse, contiguous, terminal-only and long-chain selections.
        Expectation: Active swap layers link in order, with no group for terminal-only swaps.
        """
        scenarios = (
            (5, [3], [(3, 4)]),
            (5, [3, 4], [(3, 4)]),
            (5, [4], []),
            (5, [1, 3], [(1, 3), (3, 4)]),
            (5, [0, 1, 2, 3, 4], [(0, 1), (1, 2), (2, 3), (3, 4)]),
            (9, [2, 3, 5, 8], [(2, 3), (3, 5), (5, 8)]),
            (10, [2, 3, 5, 8], [(2, 3), (3, 5), (5, 8), (8, 9)]),
        )
        for layer_count, layers, pairs in scenarios:
            configs = {
                "inputs": ActivationCheckpointConfig(
                    mode="full", full=FullCheckpointConfig(recompute_layer=layers, swap_inputs=True)
                ),
                "exclude": ActivationCheckpointConfig(
                    mode="full",
                    full=FullCheckpointConfig(
                        recompute_layer=layers,
                        exclude_region=FullExcludeRegionConfig(swap={"module_a": layers}),
                    ),
                ),
                "selective": ActivationCheckpointConfig(
                    mode="selective", selective=SelectiveCheckpointConfig(swap={"module_b": layers})
                ),
            }
            for source, config in configs.items():
                with self.subTest(layer_count=layer_count, layers=layers, source=source):
                    model = _Owner(keys=tuple(str(index) for index in range(layer_count)))
                    _apply_activation_checkpointing(model, config)
                    if not pairs:
                        blocks = list(model.decoder.values())
                        self.assertEqual(SwapManager().active_group_count(), 0)
                        if source == "inputs":
                            self.assertIsInstance(blocks[layers[0]], CheckpointWrapper)
                            self.assertEqual(
                                blocks[layers[0]].checkpoint_kwargs,
                                {"swap_inputs": False},
                            )
                        elif source == "exclude":
                            self.assertIsInstance(
                                blocks[layers[0]].module_a,
                                CheckpointExcludeWrapper,
                            )
                            self.assertFalse(blocks[layers[0]].module_a.swap)
                        else:
                            self.assertNotIsInstance(blocks[layers[0]].module_b, SwapWrapper)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            self._check_transfers(model, layers, pairs)
                        self.assertFalse(
                            any("outside an active swap group" in str(item.message) for item in caught)
                        )
                    else:
                        self._check_transfers(model, layers, pairs)
                    del model
                    self.assertEqual(SwapManager().active_group_count(), 0)

    def _check_transfers(
        self,
        model: _Owner,
        sources: list[int],
        pairs: list[tuple[int, int]],
    ) -> None:
        """Trace the real layer hooks, replacing only accelerator transfer calls on CPU."""
        blocks = list(model.decoder.values())
        sources_with_outgoing = {source for source, _ in pairs}
        incoming = {anchor: source for source, anchor in pairs}
        wired = {index for pair in pairs for index in pair}
        manager = SwapManager()
        self.assertEqual(manager.active_group_count(), len(wired))
        names = {index: blocks[index]._swap_group_name for index in wired}
        trace = Mock()
        trace.forward.return_value = None
        trace.backward.return_value = None
        for index, block in enumerate(blocks):
            block.register_forward_pre_hook(lambda *_, i=index: trace.forward(i))
            block.register_full_backward_pre_hook(lambda *_, i=index: trace.backward(i), prepend=True)
        with patch.multiple(
            manager,
            launch_offload=trace.offload,
            wait_offload=trace.wait_offload,
            launch_load=trace.load,
            wait_load=trace.wait_load,
        ), patch.object(manager, "add_storage", wraps=manager.add_storage) as add_storage:
            loss = model(torch.randn(4, 2, requires_grad=True)).square().sum()
            self.assertEqual(
                {entry.args[0] for entry in add_storage.call_args_list},
                {names[index] for index in sources_with_outgoing},
            )
            loss.backward()

        expected = []
        for index in range(len(blocks)):
            expected.append(call.forward(index))
            if index in sources_with_outgoing:
                expected.append(call.offload(names[index]))
            if index in incoming:
                expected.append(call.wait_offload(names[incoming[index]]))
        for index in reversed(range(len(blocks))):
            expected.append(call.backward(index))
            if index in incoming:
                expected.append(call.load(names[incoming[index]]))
            if index in sources_with_outgoing:
                expected.append(call.wait_load(names[index]))
        self.assertEqual(trace.mock_calls, expected)

    def test_swap_chains_follow_each_stack_independently(self) -> None:
        """Feature: Independent input swaps for multimodal stacks.

        Description: Run vision before the decoder, opposite to registration order.
        Expectation: Each stack waits only for its own transfers and the single output block stays resident.
        """
        model = _VlmOwner()
        config = ActivationCheckpointConfig(
            mode="full",
            full=FullCheckpointConfig(
                recompute_layer=["0-4"],
                swap_inputs=True,
                exclude_region=FullExcludeRegionConfig(swap={"module_b": [4]}),
            ),
        )
        _apply_activation_checkpointing(model, config)
        output = model.output_layers[0]
        self.assertFalse(output.checkpoint_kwargs["swap_inputs"])
        self.assertIsInstance(output.module_b, CheckpointExcludeWrapper)
        self.assertFalse(output.module_b.swap)
        self.assertFalse(hasattr(output, "_swap_group_name"))
        manager = SwapManager()
        self.assertEqual(manager.active_group_count(), 4)
        trace = Mock()
        with patch.multiple(
            manager,
            launch_offload=trace.offload,
            wait_offload=trace.wait_offload,
            launch_load=trace.load,
            wait_load=trace.wait_load,
        ):
            hidden = torch.randn(4, 2, requires_grad=True)
            for layer in (*model.vision.blocks, *model.layers, output):
                hidden = layer(hidden)
            hidden.sum().backward()

        vision = model.vision.blocks[0]._swap_group_name
        decoder = model.layers[0]._swap_group_name
        self.assertEqual(trace.mock_calls, [
            call.offload(vision), call.wait_offload(vision),
            call.offload(decoder), call.wait_offload(decoder),
            call.load(decoder), call.wait_load(decoder),
            call.load(vision), call.wait_load(vision),
        ])

    def test_hybrid_shares_one_group_per_layer(self) -> None:
        """Feature: Hybrid swap grouping and resource ownership.

        Description: Combine full inputs, full exclusions and multiple selective swap targets.
        Expectation: Each layer has one set of hooks and each target retains its own pool options.
        """
        model = _Owner(keys=("0", "1", "2", "3", "4"))
        config = ActivationCheckpointConfig(
            mode="hybrid",
            full=FullCheckpointConfig(
                recompute_layer=[1, 4],
                swap_inputs=True,
                exclude_region=FullExcludeRegionConfig(swap={"module_a": [1, 4], "cpu_pool": 2}),
            ),
            selective=SelectiveCheckpointConfig(
                swap={"module_a": [2], "module_b": [2], "group_swap": False, "cpu_pool": 1},
            ),
        )
        manager = SwapManager()
        with patch.object(manager, "set_forward_prefetch_layer", wraps=manager.set_forward_prefetch_layer) as pair:
            _apply_activation_checkpointing(model, config)
        _, full, selective, between, terminal = model.decoder.values()
        self.assertEqual(pair.call_args_list, [call(full, selective), call(selective, terminal)])
        self.assertEqual(full.checkpoint_kwargs, {"swap_inputs": True})
        self.assertEqual(terminal.checkpoint_kwargs, {"swap_inputs": True})
        for layer in (full, selective, terminal):
            self.assertEqual(len(layer._forward_pre_hooks), 1)
            self.assertEqual(len(layer._forward_hooks), 1)
            self.assertEqual(len(layer._backward_pre_hooks), 1)
            self.assertEqual(len(layer._backward_hooks), 1)
        self.assertFalse(hasattr(between, "_swap_group_name"))
        self.assertEqual(len(between._forward_pre_hooks), 0)
        self.assertFalse(hasattr(selective.module_a, "_swap_group_name"))
        self.assertFalse(hasattr(selective.module_b, "_swap_group_name"))
        with patch.object(manager, "add_storage", wraps=manager.add_storage) as add_storage:
            with patch.object(manager, "launch_offload"), patch.object(manager, "wait_offload"):
                model(torch.randn(4, 2, requires_grad=True))
            options = [
                (name, tensor.group_swap, tensor.cpu_pool)
                for (name, storage), _ in add_storage.call_args_list
                for tensor in storage.iter_swap_tensors()
            ]
        self.assertEqual(options, [
            (full._swap_group_name, False, None),
            (full._swap_group_name, True, full.module_a.cpu_pool),
            (selective._swap_group_name, False, selective.module_a.cpu_pool),
            (selective._swap_group_name, False, selective.module_b.cpu_pool),
        ])

    def test_selective_mode_ignores_inactive_full_config(self) -> None:
        """Selective mode should not turn an inactive full config into whole-layer wrappers."""
        model = _Model()
        original_layers = tuple(model.tower.decoder.values())
        config = ActivationCheckpointConfig(
            mode="selective",
            full=FullCheckpointConfig(recompute_layer=[1], swap_inputs=True),
            selective=SelectiveCheckpointConfig(recompute={"module_a": [0]}),
        )

        _apply_activation_checkpointing(model, config)

        self.assertEqual(tuple(model.tower.decoder.values()), original_layers)
        self.assertIsInstance(model.tower.decoder["2"].module_a, CheckpointWrapper)
        self.assertEqual(SwapManager().active_group_count(), 0)
        self.assertTrue(
            all(not isinstance(layer, CheckpointWrapper) for layer in model.tower.decoder.values())
        )

    def test_off_mode_is_a_no_op(self) -> None:
        """Off mode should not discover layers, allocate pools, or install wrappers."""
        model = _UnmarkedModel()

        result = _apply_activation_checkpointing(model, ActivationCheckpointConfig(mode="off"))

        self.assertIs(result, model)
        self.assertEqual(model.gradient_checkpointing_disable_calls, 0)
        self.assertEqual(SwapManager().active_group_count(), 0)

    def test_model_targets_do_not_require_transformer_layer_discovery(self) -> None:
        """Model-root targets should work on modules without discoverable transformer layers."""
        model = _UnmarkedModel()
        embed_tokens = model.embed_tokens
        lm_head = model.lm_head
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute=["embed_tokens", "lm_head"],
            ),
        )

        _apply_activation_checkpointing(model, config)

        self.assertIsInstance(model.embed_tokens, CheckpointWrapper)
        self.assertIs(model.embed_tokens._wrapped_module, embed_tokens)
        self.assertIsInstance(model.lm_head, CheckpointWrapper)
        self.assertIs(model.lm_head._wrapped_module, lm_head)
        self.assertEqual(model.gradient_checkpointing_disable_calls, 1)

    def test_model_target_recompute_preserves_embedding_and_head_gradients(self) -> None:
        """Integer embedding inputs and a model-level head should retain baseline gradients."""
        model = _UnmarkedModel()
        baseline = copy.deepcopy(model)
        input_ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute=["embed_tokens", "lm_head"],
            ),
        )

        baseline_output = baseline(input_ids)
        baseline_output.sum().backward()
        _apply_activation_checkpointing(model, config)
        output = model(input_ids)
        output.sum().backward()

        self.assertTrue(torch.equal(output, baseline_output))
        self.assertTrue(
            torch.equal(model.embed_tokens.weight.grad, baseline.embed_tokens.weight.grad)
        )
        self.assertTrue(torch.equal(model.lm_head.weight.grad, baseline.lm_head.weight.grad))

    def test_model_target_recompute_preserves_tied_weights_and_state_dict_names(self) -> None:
        """Wrapping embedding and head modules should preserve their shared parameter contract."""
        model = _UnmarkedModel()
        model.lm_head.weight = model.embed_tokens.weight
        tied_weight = model.embed_tokens.weight
        state_dict_keys = tuple(model.state_dict())
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute=["embed_tokens", "lm_head"],
            ),
        )

        _apply_activation_checkpointing(model, config)

        self.assertIs(model.embed_tokens.weight, tied_weight)
        self.assertIs(model.lm_head.weight, tied_weight)
        self.assertEqual(tuple(model.state_dict()), state_dict_keys)

    def test_model_targets_reject_layer_subtrees_and_module_aliases(self) -> None:
        """Model paths should not bypass layer scope or select one module through aliases."""
        for module_path in ("tower.decoder.2.module_a", "tower.decoder", "tower"):
            with self.subTest(module_path=module_path):
                model = _Model()
                config = ActivationCheckpointConfig(
                    mode="selective",
                    selective=SelectiveCheckpointConfig(recompute=[module_path]),
                )
                with self.assertRaisesRegex(ValueError, "must be outside transformer layers"):
                    _apply_activation_checkpointing(model, config)
                self.assertEqual(model.gradient_checkpointing_disable_calls, 0)

        model = _Model()
        model.alias_head = model.lm_head
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(recompute=["lm_head", "alias_head"]),
        )
        with self.assertRaisesRegex(ValueError, "aliases"):
            _apply_activation_checkpointing(model, config)
        self.assertIs(model.lm_head, model.alias_head)
        self.assertEqual(model.gradient_checkpointing_disable_calls, 0)

    def test_invalid_model_path_fails_before_any_mutation(self) -> None:
        """A missing model-root path should fail before native checkpointing is disabled."""
        model = _Model()
        embed_tokens = model.model.embed_tokens
        lm_head = model.lm_head
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(recompute=["model.missing"]),
        )

        with self.assertRaisesRegex(ValueError, "model.missing.*does not exist"):
            _apply_activation_checkpointing(model, config)

        self.assertIs(model.model.embed_tokens, embed_tokens)
        self.assertIs(model.lm_head, lm_head)
        self.assertEqual(model.gradient_checkpointing_disable_calls, 0)

    def test_model_target_apply_failure_rolls_back_wrappers_and_marks(self) -> None:
        """A model-level wrapper failure should restore prior model targets."""
        model = _Model()
        embed_tokens = model.model.embed_tokens
        lm_head = model.lm_head
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute=["model.embed_tokens", "lm_head"],
            ),
        )
        wrapper_calls = 0

        def fail_second_wrapper(module: nn.Module) -> nn.Module:
            """Wrap the first model target and fail on the second target."""
            nonlocal wrapper_calls
            wrapper_calls += 1
            if wrapper_calls == 2:
                raise RuntimeError("injected model wrapper failure")
            return real_checkpoint_wrapper(module)

        with patch(
            f"{_ACTIVATION_CHECKPOINT_MODULE}.checkpoint_wrapper",
            side_effect=fail_second_wrapper,
        ), self.assertRaisesRegex(RuntimeError, "injected model wrapper failure"):
            _apply_activation_checkpointing(model, config)

        self.assertIs(model.model.embed_tokens, embed_tokens)
        self.assertIs(model.lm_head, lm_head)
        self.assertTrue(all(not hasattr(module, "_is_wrapped") for module in model.modules()))

    def test_active_mode_disables_native_checkpointing_before_wrapping(self) -> None:
        """HyperParallel wrappers should not nest under HuggingFace checkpointing."""
        model = _Model()
        model.tower.gradient_checkpointing = True
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(recompute={"module_a": [0]}),
        )

        def wrap_after_native_disable(module: nn.Module) -> nn.Module:
            """Verify native checkpointing is disabled before wrapper construction."""
            self.assertFalse(model.tower.gradient_checkpointing)
            return real_checkpoint_wrapper(module)

        with patch(
            f"{_ACTIVATION_CHECKPOINT_MODULE}.checkpoint_wrapper",
            side_effect=wrap_after_native_disable,
        ):
            _apply_activation_checkpointing(model, config)

        self.assertEqual(model.gradient_checkpointing_disable_calls, 1)
        self.assertIsInstance(model.tower.decoder["2"].module_a, CheckpointWrapper)

    def test_invalid_module_path_fails_before_any_mutation(self) -> None:
        """Resolve failures should leave every selected layer untouched."""
        model = _Model()
        originals = tuple(model.tower.decoder.values())
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute={"missing": [0], "module_a": [1]},
            ),
        )

        with self.assertRaisesRegex(ValueError, "layer 0.*missing.*does not exist"):
            _apply_activation_checkpointing(model, config)

        self.assertEqual(tuple(model.tower.decoder.values()), originals)
        self.assertEqual(model.gradient_checkpointing_disable_calls, 0)
        self.assertTrue(all(not hasattr(module, "_is_wrapped") for module in model.modules()))

    def test_apply_failure_rolls_back_modules_and_overlap_marks(self) -> None:
        """A wrapper-construction failure should restore the original model tree."""
        model = _Model()
        originals = tuple(model.tower.decoder.values())
        config = ActivationCheckpointConfig(
            mode="full",
            full=FullCheckpointConfig(recompute_layer=["0-1"]),
        )
        wrapper_calls = 0

        def fail_second_wrapper(module: nn.Module, *, swap_inputs: bool) -> nn.Module:
            """Wrap the first layer and inject a failure for the second."""
            nonlocal wrapper_calls
            wrapper_calls += 1
            if wrapper_calls == 2:
                raise RuntimeError("injected wrapper failure")
            return real_checkpoint_wrapper(module, swap_inputs=swap_inputs)

        with patch(
            f"{_ACTIVATION_CHECKPOINT_MODULE}.checkpoint_wrapper",
            side_effect=fail_second_wrapper,
        ), self.assertRaisesRegex(RuntimeError, "injected wrapper failure"):
            _apply_activation_checkpointing(model, config)

        self.assertEqual(tuple(model.tower.decoder.values()), originals)
        self.assertTrue(all(not hasattr(module, "_is_wrapped") for module in model.modules()))
        self.assertEqual(SwapManager().active_group_count(), 0)

    def test_prefetch_failure_rolls_back_hooks_groups_and_wrappers(self) -> None:
        """A partial prefetch registration should be fully torn down."""
        model = _Model()
        originals = tuple(model.tower.decoder.values())
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                swap={"module_b": ["0-2"]},
            ),
        )
        real_set_prefetch = SwapManager.set_forward_prefetch_layer
        prefetch_calls = 0

        def fail_second_prefetch(
            manager: SwapManager,
            first_layer: nn.Module,
            second_layer: nn.Module,
        ) -> None:
            """Register the pair, then fail after the second registration."""
            nonlocal prefetch_calls
            prefetch_calls += 1
            real_set_prefetch(manager, first_layer, second_layer)
            if prefetch_calls == 2:
                raise RuntimeError("injected prefetch failure")

        with patch.object(
            SwapManager,
            "set_forward_prefetch_layer",
            autospec=True,
            side_effect=fail_second_prefetch,
        ), self.assertRaisesRegex(RuntimeError, "injected prefetch failure"):
            _apply_activation_checkpointing(model, config)

        self.assertEqual(tuple(model.tower.decoder.values()), originals)
        self.assertTrue(all(not hasattr(module, "_is_wrapped") for module in model.modules()))
        self.assertEqual(SwapManager().active_group_count(), 0)

    def test_compile_and_layer_range_errors_are_explicit(self) -> None:
        """Compile conflicts and out-of-range layers should fail before wrapping."""
        model = _Model()
        config = ActivationCheckpointConfig(
            mode="full",
            full=FullCheckpointConfig(recompute_layer=[4]),
        )
        with self.assertRaisesRegex(ValueError, "layer 4.*range 0-3"):
            _apply_activation_checkpointing(model, config)

        compile_configs = (
            ActivationCheckpointConfig(mode="full"),
            ActivationCheckpointConfig(
                mode="selective",
                selective=SelectiveCheckpointConfig(recompute={"module_a": [0]}),
            ),
            ActivationCheckpointConfig(
                mode="hybrid",
                full=FullCheckpointConfig(recompute_layer=[0]),
                selective=SelectiveCheckpointConfig(recompute={"module_a": [1]}),
            ),
        )
        for compile_config in compile_configs:
            with self.subTest(mode=compile_config.mode), self.assertRaisesRegex(
                ValueError,
                "not supported with torch.compile",
            ):
                _apply_activation_checkpointing(model, compile_config, enable_compile=True)


if __name__ == "__main__":
    unittest.main()
