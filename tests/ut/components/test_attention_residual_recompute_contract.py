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
"""Contracts for Trainer-managed layer-level recomputation with AttentionResidual."""

from __future__ import annotations

import gc
from types import SimpleNamespace
import unittest
import weakref

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.modules import AttentionResidual
from hyper_parallel.core.activation_memory import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.distributed.activation_checkpoint import _apply_activation_checkpointing
from hyper_parallel.trainer.config.parallelism import (
    ActivationCheckpointConfig,
    FullCheckpointConfig,
    FullExcludeRegionConfig,
    SelectiveCheckpointConfig,
)

BATCH, SEQUENCE, HIDDEN = 2, 4, 8
NUM_LAYERS, LAYERS_PER_BLOCK = 4, 2


class _CountingLinear(nn.Module):
    """Linear projection that counts forward executions (including replay)."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.call_count = 0

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply projection and record one execution."""
        self.call_count += 1
        return torch.tanh(self.proj(hidden_states))


class _CountingAttentionResidual(nn.Module):
    """Wrap AttentionResidual to count forward executions across replay."""

    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.inner = AttentionResidual(config=config)
        self.call_count = 0

    def forward(self, prefix: Tensor, history: Tensor) -> Tensor:
        """Run AttentionResidual and record one execution."""
        self.call_count += 1
        return self.inner(prefix, history)


class _BlockAttnResLayer(nn.Module):
    """One Transformer layer consuming an immutable tuple of completed block tensors."""

    def __init__(self, config: SimpleNamespace) -> None:
        super().__init__()
        self.attn_res = _CountingAttentionResidual(config)
        self.attn = _CountingLinear(config.hidden_size)
        self.mlp_res = _CountingAttentionResidual(config)
        self.mlp = _CountingLinear(config.hidden_size)

    def forward(self, prefix: Tensor, blocks: tuple[Tensor, ...]) -> Tensor:
        """Stack block history inside the layer checkpoint region and mix residuals."""
        history = torch.stack(blocks, dim=2)
        attn_in = self.attn_res(prefix, history)
        prefix = prefix + self.attn(attn_in)
        mlp_in = self.mlp_res(prefix, history)
        return prefix + self.mlp(mlp_in)


class _BlockAttnResModel(nn.Module):
    """Multi-block model passing immutable prefix tuples across checkpointed layers."""

    gradient_checkpointing = False

    def __init__(self) -> None:
        super().__init__()
        config = SimpleNamespace(
            hidden_size=HIDDEN,
            rms_norm_eps=1e-6,
            initializer_range=0.02,
            attention_residual_backend="eager",
        )
        self.layers = nn.ModuleList([_BlockAttnResLayer(config) for _ in range(NUM_LAYERS)])
        self.output_res = _CountingAttentionResidual(config)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        on_block_publish: dict[int, list[weakref.ReferenceType[Tensor]]] | None = None,
    ) -> Tensor:
        """Run layer-by-layer with immutable prefix tuples updated at block boundaries."""
        blocks: tuple[Tensor, ...] = (hidden_states,)
        prefix = hidden_states
        for layer_idx, layer in enumerate(self.layers):
            prefix = layer(prefix, blocks)
            if (layer_idx + 1) % LAYERS_PER_BLOCK == 0:
                block_idx = (layer_idx + 1) // LAYERS_PER_BLOCK
                blocks = blocks + (prefix,)
                if on_block_publish is not None:
                    on_block_publish.setdefault(block_idx, []).append(weakref.ref(prefix))
        history = torch.stack(blocks, dim=2)
        return self.output_res(prefix, history)


def _build_seeded_model() -> _BlockAttnResModel:
    """Create a deterministic model with non-zero AttnRes queries so all grads are active."""
    torch.manual_seed(17)
    model = _BlockAttnResModel()
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "projection") and isinstance(module.projection, nn.Parameter):
                module.projection.normal_(mean=0.0, std=0.1)
    return model


def _run_step(
    model: nn.Module,
    seed: int = 29,
    *,
    on_block_publish: dict[int, list[weakref.ReferenceType[Tensor]]] | None = None,
) -> tuple[float, Tensor, dict[str, Tensor]]:
    """Run one forward+backward step and return loss, input grad, and parameter grads."""
    torch.manual_seed(seed)
    inputs = torch.randn(BATCH, SEQUENCE, HIDDEN, requires_grad=True)
    output = model(inputs, on_block_publish=on_block_publish)
    loss = output.float().square().sum()
    loss.backward()
    grads = {
        name: param.grad.clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    return loss.item(), inputs.grad.clone(), grads


def _unwrap_layer(layer: nn.Module) -> _BlockAttnResLayer:
    """Return the underlying _BlockAttnResLayer through CheckpointWrapper if wrapped."""
    return layer._wrapped_module if isinstance(layer, CheckpointWrapper) else layer  # pylint: disable=protected-access


def _unwrap_child(module: nn.Module) -> nn.Module:
    """Return the underlying child module through checkpoint wrappers."""
    while isinstance(module, (CheckpointWrapper, CheckpointExcludeWrapper)):
        module = module._wrapped_module  # pylint: disable=protected-access
    return module


def _canonical_param_grads(grads: dict[str, Tensor]) -> dict[str, Tensor]:
    """Strip wrapper attribute prefixes so plain and wrapped parameter names align."""
    normalized = {}
    for name, grad in grads.items():
        clean = name.replace("_wrapped_module.", "")
        normalized[clean] = grad
    return normalized


class TestAttentionResidualRecomputeContract(unittest.TestCase):
    """Verify Trainer-unified layer-level recomputation contracts for AttentionResidual."""

    def setUp(self) -> None:
        """Pin checkpoint device type to CPU for host-independent tests."""
        self._previous_device_type = DefaultDeviceType.get_device_type()
        DefaultDeviceType.set_device_type("cpu")

    def tearDown(self) -> None:
        """Restore the previous checkpoint device type."""
        DefaultDeviceType.set_device_type(self._previous_device_type)

    def _assert_matches_plain(
        self,
        plain_result: tuple[float, Tensor, dict[str, Tensor]],
        candidate_result: tuple[float, Tensor, dict[str, Tensor]],
    ) -> None:
        """Verify candidate loss, input gradient, and parameter gradients match plain execution."""
        plain_loss, plain_in_grad, plain_grads = plain_result
        cand_loss, cand_in_grad, cand_grads = candidate_result
        self.assertAlmostEqual(cand_loss, plain_loss, places=5)
        torch.testing.assert_close(cand_in_grad, plain_in_grad)
        norm_plain = _canonical_param_grads(plain_grads)
        norm_cand = _canonical_param_grads(cand_grads)
        self.assertEqual(set(norm_cand.keys()), set(norm_plain.keys()))
        for name, expected in norm_plain.items():
            torch.testing.assert_close(norm_cand[name], expected, msg=f"grad mismatch on {name}")

    def test_layer_full_checkpoint_matches_plain_and_recomputes_per_layer(self) -> None:
        """Feature: Trainer full layer-level recomputation with Block AttnRes.
        Description: Wrap every layer with CheckpointWrapper via Trainer activation_checkpoint.
        Expectation: Loss and all gradients match plain execution; each layer recomputes once.
        """
        plain_model = _build_seeded_model()
        ckpt_model = _build_seeded_model()
        _apply_activation_checkpointing(ckpt_model, ActivationCheckpointConfig(mode="full"))

        for layer in ckpt_model.layers:
            self.assertIsInstance(layer, CheckpointWrapper)

        plain_res = _run_step(plain_model)
        ckpt_res = _run_step(ckpt_model)
        self._assert_matches_plain(plain_res, ckpt_res)

        for layer in ckpt_model.layers:
            inner = _unwrap_layer(layer)
            self.assertEqual(inner.attn_res.call_count, 2)
            self.assertEqual(inner.attn.call_count, 2)
            self.assertEqual(inner.mlp_res.call_count, 2)
            self.assertEqual(inner.mlp.call_count, 2)

    def test_layer_full_with_excluded_attn_res_skips_attn_res_replay(self) -> None:
        """Feature: Layer full recompute combined with CheckpointExcludeWrapper on AttnRes.
        Description: Exclude attn_res and mlp_res via Trainer full.exclude_region.save.
        Expectation: Loss and gradients match plain; excluded AttnRes runs once, attn/mlp twice.
        """
        plain_model = _build_seeded_model()
        ckpt_model = _build_seeded_model()
        config = ActivationCheckpointConfig(
            mode="full",
            full=FullCheckpointConfig(
                recompute_layer=["0-3"],
                exclude_region=FullExcludeRegionConfig(
                    save={"attn_res": ["0-3"], "mlp_res": ["0-3"]},
                ),
            ),
        )
        _apply_activation_checkpointing(ckpt_model, config)

        for layer in ckpt_model.layers:
            self.assertIsInstance(layer, CheckpointWrapper)
            inner = _unwrap_layer(layer)
            self.assertIsInstance(inner.attn_res, CheckpointExcludeWrapper)
            self.assertIsInstance(inner.mlp_res, CheckpointExcludeWrapper)

        plain_res = _run_step(plain_model)
        ckpt_res = _run_step(ckpt_model)
        self._assert_matches_plain(plain_res, ckpt_res)

        for layer in ckpt_model.layers:
            inner = _unwrap_layer(layer)
            self.assertEqual(_unwrap_child(inner.attn_res).call_count, 1)
            self.assertEqual(_unwrap_child(inner.mlp_res).call_count, 1)
            self.assertEqual(inner.attn.call_count, 2)
            self.assertEqual(inner.mlp.call_count, 2)

    def test_selective_recompute_on_attn_res_matches_plain(self) -> None:
        """Feature: Trainer selective recompute targeting AttentionResidual submodules.
        Description: Recompute only attn_res and mlp_res via Trainer selective.recompute.
        Expectation: Loss and gradients match plain; AttnRes runs twice, attn/mlp run once.
        """
        plain_model = _build_seeded_model()
        ckpt_model = _build_seeded_model()
        config = ActivationCheckpointConfig(
            mode="selective",
            selective=SelectiveCheckpointConfig(
                recompute={"attn_res": ["0-3"], "mlp_res": ["0-3"]},
            ),
        )
        _apply_activation_checkpointing(ckpt_model, config)

        for layer in ckpt_model.layers:
            self.assertNotIsInstance(layer, CheckpointWrapper)
            self.assertIsInstance(layer.attn_res, CheckpointWrapper)
            self.assertIsInstance(layer.mlp_res, CheckpointWrapper)

        plain_res = _run_step(plain_model)
        ckpt_res = _run_step(ckpt_model)
        self._assert_matches_plain(plain_res, ckpt_res)

        for layer in ckpt_model.layers:
            self.assertEqual(_unwrap_child(layer.attn_res).call_count, 2)
            self.assertEqual(_unwrap_child(layer.mlp_res).call_count, 2)
            self.assertEqual(layer.attn.call_count, 1)
            self.assertEqual(layer.mlp.call_count, 1)

    def test_prefix_tuple_releases_later_block_before_early_layer_backward(self) -> None:
        """Feature: Per-block LIFO memory release with immutable prefix tuples.
        Description: Track Block 2 tensor via weakref while running layer-level full recompute.
        Expectation: Once backward finishes layers consuming Block 2 and enters Layer 0 backward,
            Block 2 is already released instead of being pinned by Layer 0's checkpoint inputs.
        """
        model = _build_seeded_model()
        _apply_activation_checkpointing(model, ActivationCheckpointConfig(mode="full"))

        published_refs: dict[int, list[weakref.ReferenceType[Tensor]]] = {}
        block2_alive_in_layer0_backward: list[bool] = []

        layer0_inner = _unwrap_layer(model.layers[0])

        def _check_block2_released(grad: Tensor) -> None:
            self.assertIsNotNone(grad)
            gc.collect()
            ref = published_refs[2][0]
            block2_alive_in_layer0_backward.append(ref() is not None)

        handle = layer0_inner.attn.proj.weight.register_hook(_check_block2_released)
        try:
            _run_step(model, on_block_publish=published_refs)
        finally:
            handle.remove()

        self.assertEqual(len(block2_alive_in_layer0_backward), 1)
        self.assertFalse(
            block2_alive_in_layer0_backward[0],
            "Block 2 tensor should be released before Layer 0 backward finishes",
        )


if __name__ == "__main__":
    unittest.main()
