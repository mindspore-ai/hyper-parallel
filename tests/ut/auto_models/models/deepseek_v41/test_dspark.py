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
"""Component tests for the trainable DeepSeek-V4.1 DSpark drafter."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel import init_empty_weights
from hyper_parallel.components.modules import RotaryEmbedding
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.core.activation_memory import CheckpointWrapper
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMLoss
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.modules.module_family import get_family_build_info, get_family_construction_context
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.activation_checkpoint import _apply_activation_checkpointing
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
from hyper_parallel.trainer.config.parallelism import ActivationCheckpointConfig, SelectiveCheckpointConfig
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41DSpark, DeepseekV41ForCausalLM, DeepseekV41VisionAligner, DeepseekV41VisionTower,
)
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps, PreparedWeight


def _small_config() -> SimpleNamespace:
    """Return a CPU-sized DSpark configuration."""
    return SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=16,
        partial_rotary_factor=0.5,
        q_lora_rank=24,
        o_groups=2,
        o_lora_rank=8,
        rms_norm_eps=1.0e-6,
        rope_theta=10000.0,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        hc_eps=1.0e-6,
        vocab_size=64,
        initializer_range=0.02,
        v41_dspark_depth=1,
        v41_dspark_block_size=3,
        v41_dspark_window=4,
        v41_dspark_markov_rank=8,
        v41_dspark_noise_token_id=63,
        v41_dspark_target_layer_ids=(1, 2),
        v41_dspark_confidence_coeff=0.1,
        v41_dspark_loss_chunk_size=4,
    )


class _TinyMlp(nn.Module):
    """Minimal MoE stand-in matching the stage FFN calling convention."""

    def __init__(self, hidden: int) -> None:
        """Create the single projection used as the stage FFN."""
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project the flattened draft stream like the crop MoE forward."""
        del input_ids, image_mask
        return self.proj(hidden_states)


def _build(config: SimpleNamespace) -> tuple[DeepseekV41DSpark, nn.Linear]:
    """Construct the drafter plus the tied backbone head surface."""
    torch.manual_seed(7)
    rotary = RotaryEmbedding(config=SimpleNamespace(
        dim=int(config.head_dim * config.partial_rotary_factor), base=config.rope_theta, rope_type="default",
        factor=1.0, attention_factor=1.0, max_position_embeddings=4096, mrope_section=(),
    ))
    dspark = DeepseekV41DSpark(
        config, mlp_factory=lambda *, module_fqn: _TinyMlp(config.hidden_size), rotary_emb=rotary,
    )
    head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    return dspark, head


def _batch(config: SimpleNamespace, batch: int = 2, seq: int = 10):
    """Return deterministic inputs with an ignored prefix."""
    generator = torch.Generator().manual_seed(11)
    input_ids = torch.randint(1, config.vocab_size - 1, (batch, seq), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    targets = [torch.randn(batch, seq, config.hidden_size) for _ in config.v41_dspark_target_layer_ids]
    inputs_embeds = torch.randn(batch, seq, config.hidden_size)
    return input_ids, labels, targets, inputs_embeds


class DSparkComponentTest(unittest.TestCase):
    """Validate structure, gradient isolation, and target alignment."""

    def test_low_precision_projection_gradients(self) -> None:
        """Feature: Vision and draft projection training.
        Description: Run real module forwards with identity MXFP8 operators on aligned shapes.
        Expectation: Outputs and all eight selected weight gradients match dense execution.
        """
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(7)
        config = _small_config()
        config.v41_dspark_markov_rank = 32
        vision = SimpleNamespace(
            hidden_size=32, v41_vision_hidden_size=32, v41_vision_patch_size=8, v41_vision_num_attention_heads=4,
            v41_vision_intermediate_size=64, v41_vision_num_hidden_layers=1, v41_vision_rope_theta=10000.0,
            v41_vision_downsample_ratio=2,
        )
        paths = ("model.vision.patch_embed.proj", "model.vision.blocks.*.mlp.*", "model.aligner.*",
                 "dspark.main_proj", "dspark.markov_head.head")
        context = {"low_precision": LowPrecisionConfig(enabled=True, linear=[{"match": p} for p in paths])}
        draft, head = _build(config)
        ids, labels, targets, embeds = _batch(config)
        cases = (
            (DeepseekV41VisionTower(vision), DeepseekV41VisionTower, (torch.randn(16, 3, 8, 8), 4, 4), 4),
            (DeepseekV41VisionAligner(vision), DeepseekV41VisionAligner, (torch.randn(16, 32), 4, 4), 2),
            (draft, DeepseekV41DSpark, (targets, ids, labels, embeds, head), 2),
        )
        for reference, cls, args, count in cases:
            with self.subTest(cls=cls), patch(
                "hyper_parallel.components.modules.linear.linear_family.build_linear_strategy",
                side_effect=lambda *a, **kw: MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps())),
            ):
                if cls is DeepseekV41DSpark:
                    model = cls(config, mlp_factory=lambda *, module_fqn: _TinyMlp(config.hidden_size),
                                rotary_emb=draft.rotary_emb, context=context, module_fqn="dspark")
                else:
                    model = cls(vision, context=context)
                model.load_state_dict(reference.state_dict(), strict=True)
                weights = {f"{name}.weight": PreparedWeight.apply(layer.weight, layer.strategy.quantizer)
                           for name, layer in model.named_modules() if isinstance(layer, LowPrecisionLinear)}
                self.assertEqual(len(weights), count)
                expected = reference(*args)
                actual = torch.func.functional_call(model, weights, args)
                if cls is DeepseekV41DSpark:
                    actual, expected = actual[0], expected[0]
                torch.testing.assert_close(actual, expected)
                grads = torch.autograd.grad(actual.sum(), [model.get_parameter(name) for name in weights])
                oracle = torch.autograd.grad(expected.sum(), [reference.get_parameter(name) for name in weights])
                torch.testing.assert_close(grads, oracle)

    def test_forward_produces_finite_losses_and_metrics(self):
        """A full forward returns finite loss values and metric entries."""
        config = _small_config()
        dspark, head = _build(config)
        input_ids, labels, targets, embeds = _batch(config)
        loss, metrics = dspark(targets, input_ids, labels, embeds, head)
        self.assertTrue(torch.isfinite(loss).item(), "DSpark loss must be finite")
        for name in ("dspark_ce", "dspark_confidence_bce", "dspark_draft_accuracy",
                     "dspark_supervised_tokens"):
            self.assertIn(name, metrics, f"missing metric {name}")
            self.assertTrue(torch.isfinite(metrics[name].float()).item(), f"{name} must be finite")

    def test_requires_detached_target_hiddens(self):
        """Grad-carrying backbone hiddens are rejected up front."""
        config = _small_config()
        dspark, head = _build(config)
        input_ids, labels, targets, embeds = _batch(config)
        targets[0] = targets[0].clone().requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "detached"):
            dspark(targets, input_ids, labels, embeds, head)

    def test_gradients_stay_inside_the_drafter(self):
        """The DSpark objective must not reach tied backbone surfaces."""
        config = _small_config()
        dspark, head = _build(config)
        input_ids, labels, targets, embeds = _batch(config)
        loss, _ = dspark(targets, input_ids, labels, embeds, head)
        loss.backward()
        self.assertIsNone(head.weight.grad, "tied head must stay frozen under DSpark loss")
        touched = [name for name, parameter in dspark.named_parameters()
                   if parameter.grad is not None and parameter.grad.abs().sum() > 0]
        self.assertTrue(any(name.startswith("stages.0.self_attn") for name in touched))
        self.assertTrue(any(name.startswith("main_proj") for name in touched))
        self.assertTrue(any(name.startswith("markov_head") for name in touched))
        self.assertTrue(any(name.startswith("confidence_head") for name in touched))
        self.assertTrue(any(name == "noise_embedding" for name in touched))

    def test_supervised_targets_align_with_future_tokens(self):
        """Draft offset j at position t must supervise the token at t+1+j."""
        config = _small_config()
        config.v41_dspark_block_size = 2
        dspark, head = _build(config)
        batch, seq = 1, 6
        input_ids = torch.arange(1, seq + 1).unsqueeze(0)
        labels = input_ids.clone()
        targets = [torch.zeros(batch, seq, config.hidden_size) for _ in config.v41_dspark_target_layer_ids]
        embeds = torch.zeros(batch, seq, config.hidden_size)
        _, metrics = dspark(targets, input_ids, labels, embeds, head)
        # Offsets j=0 supervises t+1 (five valid positions) and j=1 supervises
        # t+2 (four valid positions); the padded tail carries IGNORE_INDEX.
        self.assertEqual(int(metrics["dspark_supervised_tokens"]), (seq - 1) + (seq - 2))

    def test_packed_documents_match_independent_draft_losses(self):
        """Feature: DSpark packed document boundaries.
        Description: Compare a packed row against processing each document in isolation.
        Expectation: No draft slot attends to or predicts a token from another document.
        """
        config = _small_config()
        dspark, head = _build(config)
        ids, _, hiddens, embeds = _batch(config, batch=1, seq=10)
        packed = SharedCompressedPackedSequence(torch.tensor([0, 3, 10]), 0, 10, 10)
        loss, metrics = dspark(hiddens, ids, None, embeds, head, packed)
        # The 3-token document contributes 2+1 targets and the 7-token one contributes 6+5+4.
        self.assertEqual(int(metrics["dspark_supervised_tokens"]), 18)
        expected = 0
        for part, count in ((slice(0, 3), 3), (slice(3, 10), 15)):
            states = [x[:, part] for x in hiddens]
            doc_loss, _ = dspark(states, ids[:, part], None, embeds[:, part], head)
            expected = expected + doc_loss * count
        torch.testing.assert_close(loss, expected / 18)

    def test_shifted_labels_keep_targets_from_input_ids(self):
        """Pre-shifted trainer labels must only mask, never shift the targets.

        The trainer hands labels over already shifted (labels[t] supervises
        input_ids[t + 1]); gathering them as target values would move the
        draft objective to t + 2 + j and the drafter would train against the
        wrong token. Capture the cross-entropy targets and pin them to
        input_ids[t + 1 + j] with the label mask aligned via labels[t + j].
        """
        config = _small_config()
        config.v41_dspark_block_size = 2
        dspark, head = _build(config)
        batch, seq = 1, 6
        input_ids = torch.arange(1, seq + 1).unsqueeze(0)
        labels = torch.cat(
            [input_ids[:, 1:], torch.full((batch, 1), IGNORE_INDEX)], dim=1)
        hiddens = [torch.zeros(batch, seq, config.hidden_size)
                   for _ in config.v41_dspark_target_layer_ids]
        embeds = torch.zeros(batch, seq, config.hidden_size)
        original = torch.nn.functional.cross_entropy
        captured = []

        def _spy(logits, target, **kwargs):
            captured.append(target.detach().clone())
            return original(logits, target, **kwargs)

        with patch.object(torch.nn.functional, "cross_entropy", side_effect=_spy):
            _, metrics = dspark(hiddens, input_ids, labels, embeds, head)
        got = torch.cat(captured).view(batch, seq, 2)
        expected = torch.tensor([[[2, 3], [3, 4], [4, 5], [5, 6],
                                  [6, IGNORE_INDEX],
                                  [IGNORE_INDEX, IGNORE_INDEX]]])
        self.assertTrue(torch.equal(got, expected),
                        msg=f"draft targets misaligned: {got.tolist()}")
        self.assertEqual(int(metrics["dspark_supervised_tokens"]), 9)

    def test_markov_head_biases_the_draft_logits(self):
        """Zeroing the Markov head must change the draft cross-entropy."""
        config = _small_config()
        dspark, head = _build(config)
        input_ids, labels, targets, embeds = _batch(config)
        with torch.no_grad():
            baseline, _ = dspark(targets, input_ids, labels, embeds, head)
            dspark.markov_head.head.weight.mul_(0.0)
            ablated, _ = dspark(targets, input_ids, labels, embeds, head)
        self.assertNotAlmostEqual(float(baseline), float(ablated), places=6,
                                  msg="Markov bias must influence the draft objective")

    def test_none_labels_supervise_from_input_ids(self):
        """Without labels the drafter supervises all next tokens."""
        config = _small_config()
        config.v41_dspark_block_size = 2
        dspark, head = _build(config)
        batch, seq = 1, 6
        input_ids = torch.arange(1, seq + 1).unsqueeze(0)
        targets = [torch.zeros(batch, seq, config.hidden_size) for _ in config.v41_dspark_target_layer_ids]
        embeds = torch.zeros(batch, seq, config.hidden_size)
        _, metrics = dspark(targets, input_ids, None, embeds, head)
        self.assertEqual(int(metrics["dspark_supervised_tokens"]), (seq - 1) + (seq - 2))

    def test_zero_depth_configuration_is_rejected(self):
        """Constructing with no stages/targets is a configuration error."""
        config = _small_config()
        config.v41_dspark_block_size = 0
        with self.assertRaises(ValueError):
            _build(config)


# Leaf parameter names of the released DeepSeek-V4.1-Flash drafter, taken from
# the mtp.* entries of model.safetensors.index.json (2401 entries, three
# stages). Stage and expert indices are collapsed to "N".
_RELEASED_DRAFTER_LEAVES = {
    "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
    "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale",
    "attn_norm.weight", "ffn_norm.weight",
    "attn.attn_sink", "attn.kv_norm.weight", "attn.q_norm.weight",
    "attn.wkv.weight", "attn.wo_a.weight", "attn.wo_b.weight",
    "attn.wq_a.weight", "attn.wq_b.weight",
    "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl",
    "ffn.shared_experts.w1.weight", "ffn.shared_experts.w2.weight",
    "ffn.shared_experts.w3.weight",
    "ffn.experts.N.w1.weight", "ffn.experts.N.w2.weight", "ffn.experts.N.w3.weight",
    "main_norm.weight", "main_proj.weight", "norm.weight",
    "markov_head.embed.weight", "markov_head.head.weight",
    "confidence_head.proj.weight",
}

# Released leaf -> our leaf. Only unambiguous correspondences are listed; the
# rest are recorded as known differences below.
_DRAFTER_RENAMES = {
    "hc_attn_base": "stages.N.attn_hc.base",
    "hc_attn_fn": "stages.N.attn_hc.fn",
    "hc_attn_scale": "stages.N.attn_hc.scale",
    "hc_ffn_base": "stages.N.ffn_hc.base",
    "hc_ffn_fn": "stages.N.ffn_hc.fn",
    "hc_ffn_scale": "stages.N.ffn_hc.scale",
    "attn.attn_sink": "stages.N.self_attn.attn_sink",
    "attn.kv_norm.weight": "stages.N.self_attn.kv_norm.weight",
    "attn.q_norm.weight": "stages.N.self_attn.q_norm.weight",
    "attn.wkv.weight": "stages.N.self_attn.wkv.weight",
    "attn.wo_a.weight": "stages.N.self_attn.wo_a.weight",
    "attn.wo_b.weight": "stages.N.self_attn.wo_b.weight",
    "attn.wq_a.weight": "stages.N.self_attn.wq_a.weight",
    "attn.wq_b.weight": "stages.N.self_attn.wq_b.weight",
    "ffn.gate.weight": "stages.N.mlp.gate.weight",
    "ffn.gate.bias": "stages.N.mlp.gate.bias",
    "ffn.gate.bias_vl": "stages.N.mlp.gate.bias_vl",
    "ffn.shared_experts.w1.weight": "stages.N.mlp.shared_experts.gate_proj.weight",
    "ffn.shared_experts.w2.weight": "stages.N.mlp.shared_experts.down_proj.weight",
    "ffn.shared_experts.w3.weight": "stages.N.mlp.shared_experts.up_proj.weight",
    "main_norm.weight": "main_norm.weight",
    "main_proj.weight": "main_proj.weight",
    "norm.weight": "norm.weight",
    "markov_head.embed.weight": "markov_head.embed.weight",
    "markov_head.head.weight": "markov_head.head.weight",
    "confidence_head.proj.weight": "confidence_head.proj.weight",
}

# Released names with no 1:1 counterpart here, and why.
_RELEASED_ONLY = {
    # The release stores 128 experts per stage separately; the crop MoE packs
    # them into two grouped tensors.
    "ffn.experts.N.w1.weight", "ffn.experts.N.w2.weight", "ffn.experts.N.w3.weight",
    # One RMSNorm per sublayer here lives inside the hyper-connection module,
    # so the stage exposes two norms the release keeps flat.
    "attn_norm.weight", "ffn_norm.weight",
}

# Ours with no counterpart in the released weights, and why.
_OURS_ONLY = {
    # Grouped expert tensors, see above.
    "stages.N.mlp.experts.gate_up_proj", "stages.N.mlp.experts.down_proj",
    # The hyper-connection sublayer norms and the stage norms.
    "stages.N.attn_hc.input_norm.weight", "stages.N.ffn_hc.input_norm.weight",
    "stages.N.input_layernorm.weight", "stages.N.post_attention_layernorm.weight",
    # The release fills draft slots from the embedding of dspark_noise_token_id;
    # this implementation learns a dedicated vector instead.
    "noise_embedding",
}


class TestDrafterMatchesReleasedLayout(unittest.TestCase):
    """The drafter's parameters correspond to the released mtp.* layout.

    FP8 ``.scale`` companions are out of scope for bf16 training and are
    excluded; every other released name must map onto a parameter here, and
    every parameter here must be accounted for.
    """

    @staticmethod
    def _model(depth: int, **context) -> DeepseekV41ForCausalLM:
        """Use a small explicit backbone and the real drafter MoE on meta."""
        fields = vars(_small_config())
        fields.update(
            hc_mult=4, hc_sinkhorn_iters=20,
            num_hidden_layers=4, n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
            v41_compress_ratios=[0, 0, 2, 2], v41_kv_source_layer_ids=[2], v41_index_source_layer_ids=[2],
            v41_vision_enabled=True, v41_vision_num_hidden_layers=1, v41_vision_hidden_size=32,
            v41_vision_num_attention_heads=4, v41_vision_intermediate_size=64, v41_vision_patch_size=14,
            v41_vision_rope_theta=10000.0, v41_vision_downsample_ratio=3,
            v41_engram_layer_ids=[], v41_engram_head_dim=8, v41_dspark_depth=depth, v41_dspark_top_k=2,
            v41_dspark_n_routed_experts=4, v41_dspark_target_layer_ids=[1, 2, 3] if depth else [],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "engram.json"
            path.write_text('{"source_model_type":"deepseek_v41","head_dim":8,"layer_ids":[],'
                            '"num_embeddings":[],"bucket_base":16}', encoding="utf-8")
            config = build_config(fields, str(path))
            with init_empty_weights():
                return DeepseekV41ForCausalLM(config, context=context)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_vision_and_draft_projection_paths(self, _mx, _hi) -> None:
        """Feature: Vision tower, aligner and draft projections.
        Description: Bind both formats to eight paths in a full meta model.
        Expectation: Only selected weights use low precision and all checkpoint shapes are preserved.
        """
        mx = {"model.vision.blocks.0.mlp.gate_proj", "model.vision.blocks.0.mlp.up_proj",
              "model.vision.blocks.0.mlp.down_proj", "model.aligner.w1", "model.aligner.w2", "dspark.main_proj"}
        hi = {"model.vision.patch_embed.proj", "dspark.markov_head.head"}
        rules = [{"match": path, "weight_format": fmt, "act_format": fmt}
                 for fmt, paths in (("mxfp8", mx), ("hif8", hi)) for path in sorted(paths)]
        reference = self._model(1)
        model = self._model(1, low_precision=LowPrecisionConfig(enabled=True, linear=rules))
        selected = {name for name, layer in model.named_modules() if isinstance(layer, LowPrecisionLinear)}
        self.assertEqual(selected, mx | hi)
        self.assertEqual({k: v.shape for k, v in model.state_dict().items()},
                         {k: v.shape for k, v in reference.state_dict().items()})
        self.assertIs(type(model.dspark.confidence_head.proj), nn.Linear)
        self.assertEqual(model.dspark.confidence_head.proj.weight.dtype, torch.float32)
        self.assertEqual(get_family_construction_context()[0], "")

    def test_vision_patch_mxfp8_alignment(self) -> None:
        """Feature: Patch embedding tile validation.
        Description: Select a 14x14 RGB projection with 588 input features.
        Expectation: MXFP8 rejects the selected path before launching a device kernel.
        """
        policy = LowPrecisionConfig(enabled=True, linear=[{"match": "model.vision.patch_embed.proj"}])
        with self.assertRaisesRegex(ValueError, r"model\.vision\.patch_embed\.proj.*588.*multiples of 32"):
            self._model(0, low_precision=policy)
        self.assertEqual(get_family_construction_context()[0], "")

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_shared_projection_paths(self, probe) -> None:
        """
        Feature: Independent shared expert policies for the backbone and drafter.
        Description: Target one decoder layer and one draft stage on meta.
        Expectation: Only the two selected projections use low precision.
        """
        del probe
        targets = {"model.layers.1.mlp.shared_experts.gate_proj", "dspark.stages.0.mlp.shared_experts.down_proj"}
        policy = LowPrecisionConfig(enabled=True, linear=[{"match": path} for path in sorted(targets)])
        model = self._model(2, low_precision=policy)
        actual = {name for name, module in model.named_modules() if isinstance(module, LowPrecisionLinear)}
        self.assertEqual(actual, targets)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_lm_head_policy(self, probe) -> None:
        """Feature: Vocabulary projection selection.
        Description: Match the top-level head with and without a drafter reading its weight.
        Expectation: DSpark reuses the head while the standalone Chunk Loss remains unsupported.
        """
        del probe
        policy = LowPrecisionConfig(enabled=True, linear=[{"match": "lm_head"}])
        context = {"low_precision": policy}
        model = self._model(0, **context)
        self.assertEqual(model.lm_head._hp_linear_rule, policy.linear[0])
        self.assertEqual(model.lm_head.quantized_parameter_specs()[0][0], "weight")
        self.assertIn("lm_head.weight", model.state_dict())
        with self.assertRaisesRegex(ValueError, "Chunk Loss.*lm_head"):
            ChunkedCausalLMLoss(chunk_size=2).bind_model(model)
        draft_model = self._model(1, **context)
        self.assertEqual(draft_model.lm_head._hp_linear_rule, policy.linear[0])
        self.assertNotIn("dspark.lm_head.weight", draft_model.state_dict())

    def _drafter_leaves(self) -> set:
        """Collapse stage and expert indices in drafter checkpoint names."""
        model = self._model(3)
        return {re.sub(r"\.\d+\.", ".N.", name) for name, _ in model.dspark.named_parameters()}

    def test_every_released_name_is_accounted_for(self):
        """No released parameter family is silently missing."""
        ours = self._drafter_leaves()
        for released in sorted(_RELEASED_DRAFTER_LEAVES):
            with self.subTest(released=released):
                if released in _RELEASED_ONLY:
                    continue
                self.assertIn(_DRAFTER_RENAMES[released], ours)

    def test_no_undocumented_parameters_here(self):
        """Anything we add beyond the released layout stays documented."""
        ours = self._drafter_leaves()
        mapped = set(_DRAFTER_RENAMES.values())
        self.assertEqual(sorted(ours - mapped - _OURS_ONLY), [])

    def test_drafter_owns_only_parameters_without_child_layouts(self) -> None:
        """Feature: Nested DSpark family layouts.
        Description: Plan a multi-stage drafter with local and distributed experts.
        Expectation: Every parameter has one owner and EP only partitions routed experts.
        """
        # The VLM recipe declares its image boundary embeddings separately from the drafter.
        markers = {name: {"tp": Replicate()} for name in ("image_start", "image_end", "image_newline")}
        overrides = {"model": ModuleShardingSpec(params=markers)}
        for tp, cp, ep, sp in ((1, 1, 1, False), (2, 1, 2, False), (2, 1, 2, True), (1, 2, 2, False), (2, 2, 2, True)):
            with self.subTest(tp=tp, cp=cp, ep=ep, sp=sp):
                context = {"tp_size": tp, "cp_size": cp, "ep_size": ep, "sequence_parallel": sp}
                model = self._model(2, **context)
                mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (2, cp, tp))
                plan = ShardingPlanner(plan_overrides=overrides).plan(model, mesh, **context)
                self.assertEqual(plan.parallel_modules["dspark.sequence"].binding_kind, "cp" if cp > 1 else "mesh")
                declared = [
                    f"{path}.{name}" for path, spec in plan.modules.items()
                    if path == "dspark" or path.startswith("dspark.") for name in spec.params
                ]
                self.assertCountEqual(declared, [f"dspark.{name}" for name, _ in model.dspark.named_parameters()])
                parent = plan.modules["dspark"].params
                self.assertIn("noise_embedding", parent)
                self.assertIn("stages.1.mlp.shared_experts.gate_proj.weight", parent)
                self.assertTrue(all(axis == Replicate() for layout in parent.values() for axis in layout.values()))
                attention = plan.modules["dspark.stages.1.self_attn"]
                self.assertIn("attn_sink", attention.params)
                self.assertEqual(attention.in_dst["draft_states"], attention.in_dst["main_states"])
                if cp > 1 or sp:
                    self.assertEqual(attention.in_dst["draft_states"]["cp" if cp > 1 else "tp"], Shard(1))
                if ep > 1:
                    experts = plan.modules["dspark.stages.1.mlp.experts"]
                    self.assertEqual(experts.params["gate_up_proj"]["ep"], Shard(0))

    def test_drafter_recompute_targets(self) -> None:
        """Feature: Framework-controlled DSpark activation checkpointing.
        Description: Select draft modules by path without wrapping expert dispatch.
        Expectation: Only requested modules are wrapped and parameter keys stay unchanged.
        """
        model = self._model(1)
        keys = set(model.dspark.state_dict())
        targets = ["dspark.stages.0.self_attn", "dspark.stages.0.mlp.shared_experts", "dspark.chunk_loss"]
        _apply_activation_checkpointing(model, ActivationCheckpointConfig(mode="off"))
        self.assertFalse(any(isinstance(module, CheckpointWrapper) for module in model.dspark.modules()))

        policy = ActivationCheckpointConfig(mode="selective", selective=SelectiveCheckpointConfig(recompute=targets))
        _apply_activation_checkpointing(model, policy)
        wrapped = [name for name, module in model.named_modules() if isinstance(module, CheckpointWrapper)]
        self.assertCountEqual(wrapped, targets)
        self.assertEqual(set(model.dspark.state_dict()), keys)

    def test_drafter_initialization_follows_global_seed(self):
        """Feature: DSpark random initialization after meta materialization.
        Description: Initialize the real draft modules from empty storage with repeated and distinct seeds.
        Expectation: Every parameter is initialized, random weights follow the seed and constants stay fixed.
        """
        def snapshot(seed: int) -> dict[str, torch.Tensor]:
            """Return freshly initialized draft parameters for the given CPU seed."""
            # Poison empty storage to catch skipped initializers even when the allocator reuses memory.
            with torch.no_grad():
                for parameter in model.dspark.parameters():
                    parameter.fill_(float("nan"))
            torch.random.default_generator.manual_seed(seed)
            _initialize_model_weights(model)
            return {name: param.detach().clone() for name, param in model.dspark.named_parameters()}

        with torch.random.fork_rng(devices=[]):
            model = self._model(1).to_empty(device="cpu")
            first, repeated, changed = snapshot(42), snapshot(42), snapshot(43)

        torch.testing.assert_close(first, repeated, rtol=0, atol=0)
        for name in ("noise_embedding", "stages.0.attn_hc.fn", "stages.0.ffn_hc.fn",
                     "stages.0.mlp.experts.gate_up_proj", "stages.0.mlp.experts.down_proj"):
            with self.subTest(name=name):
                self.assertFalse(torch.equal(first[name], changed[name]))
        stage = model.dspark.stages[0]
        for boundary in (stage.attn_hc, stage.ffn_hc):
            torch.testing.assert_close(boundary.base, torch.zeros_like(boundary.base))
            torch.testing.assert_close(boundary.scale, torch.ones_like(boundary.scale))
        torch.testing.assert_close(stage.self_attn.attn_sink, torch.zeros_like(stage.self_attn.attn_sink))

    def test_model_builds_the_drafter_only_when_depth_is_positive(self):
        """Feature: DSpark construction with the V4.1 gate family.
        Description: Build the real backbone with and without a draft stage.
        Expectation: Each gate uses its own expert count and receives one model initialization.
        """
        self.assertIsNone(self._model(0).dspark)
        on = self._model(1)
        self.assertIsInstance(on.dspark, DeepseekV41DSpark)
        self.assertEqual(on.config.v41_dspark_target_layer_ids, [1, 2, 3])
        self.assertGreater(on.dspark_loss_coeff, 0.0)
        stage = on.dspark.stages[0]
        self.assertEqual(get_family_build_info(on.dspark).origin, "direct")
        self.assertIs(get_family_build_info(on.dspark.rotary_emb).resolved.family.baseline, RotaryEmbedding)
        self.assertIsNot(on.dspark.rotary_emb, on.model.rotary_emb["main"])
        self.assertEqual(get_family_build_info(stage.self_attn).origin, "direct")
        for projection in (on.dspark.main_proj, on.dspark.markov_head.head, on.dspark.confidence_head.proj):
            self.assertIs(type(projection), nn.Linear)
        for boundary in (stage.attn_hc, stage.ffn_hc):
            self.assertEqual(get_family_build_info(boundary).origin, "direct")
            self.assertIsInstance(boundary.input_norm, torch.nn.RMSNorm)
        for mlp, experts in ((on.model.layers[0].mlp, 8), (stage.mlp, 4)):
            self.assertEqual(get_family_build_info(mlp.experts).origin, "direct")
            self.assertEqual(get_family_build_info(mlp.shared_experts).origin, "direct")
            self.assertEqual(mlp.experts.config.num_experts, experts)
            self.assertEqual(mlp.experts.config.routing_weight_mode, "output")
            gate = mlp.gate
            info = get_family_build_info(gate)
            self.assertEqual((info.origin, info.resolved.variant), ("direct", "local"))
            self.assertEqual(gate.tokens_per_expert.shape, (2, experts))
            self.assertFalse(getattr(gate, "_hp_reset_after_materialization", False))


if __name__ == "__main__":
    unittest.main()
