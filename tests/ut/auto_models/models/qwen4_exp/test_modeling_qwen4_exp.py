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
"""Direct Qwen4 construction, HF parity and checkpoint-layout regression tests."""
# pylint: disable=wrong-import-position

import inspect
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_exp", reason="Requires the optional Qwen4 Exp HF architecture")

from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration as HFModel,
)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextSparseMoeBlock as HFMoE,
)

from hyper_parallel.components.checkpoint.huggingface_load_planner import (
    load_hf_checkpoint,
)
from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.components.ops.factory import ops
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models import HyperAutoModelForCausalLM, HyperAutoModelForImageTextToText, qwen4_exp
from hyper_parallel.models._transformers import model_builder
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.module_build import model_weight_mapping
from hyper_parallel.models.qwen4_exp import modeling_qwen4_exp as qwen4_exp_modeling
from hyper_parallel.models.qwen4_exp.checkpoint_mapping import convert_gdn_state
from hyper_parallel.models.qwen4_exp.components.gated_delta_net import (
    Qwen4ExpCPGatedDeltaNet,
    Qwen4ExpTextGatedDeltaNet,
    build_gated_delta_net,
)
from hyper_parallel.models.qwen4_exp.components.moe import (
    Qwen4ExpTextSparseMoeBlock,
)
from hyper_parallel.models.qwen4_exp.data.batch import Qwen4ExpTextParallelBatch
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpVisionPatchProjection,
    build_residual,
    load_model,
)
from hyper_parallel.models.qwen4_exp.qwen4_exp_spec import MODEL_SPEC
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
from hyper_parallel.trainer.config.parser import load_training_config
from tests.common.qwen4_exp_config import tiny_config
from tests.ut.auto_models.models.qwen4_exp.test_encoder_parallel import single_card_runtime


def _training_model(directory: str, recipe: str = "qwen4_exp.yaml") -> torch.nn.Module:
    setup = DistributedSetup()
    path = Path(qwen4_exp.__file__).parent / "recipe" / recipe
    normalize_distributed_setup_overrides(setup, load_training_config(path))
    return load_model(
        directory, load_base_model=False, mtp_loss_weight=0.1,
        model_init_dtype="float32", distributed_setup=setup,
    )


class TestDirectModel(unittest.TestCase):
    """Exercise executable final modules without recipe replacements."""

    def setUp(self) -> None:
        """Keep CPU tests deterministic and bounded."""
        # HyperAutoModel otherwise materializes on the host accelerator while the HF fixtures stay on CPU.
        device = patch(
            "hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu")
        )
        device.start()
        self.addCleanup(device.stop)
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def tearDown(self) -> None:
        """Restore the caller's CPU execution policy."""
        torch.set_num_threads(self.old_threads)

    def test_sparse_attention_visibility(self) -> None:
        """Use shared QSA only for pure causal visibility and keep HF parameters."""
        config = tiny_config().text_config
        config.sparse_attention = True
        module = Qwen4ExpTextDecoderLayer(config, 2).self_attn
        reference = hf.Qwen4ExpTextAttention(config, 2)
        reference.load_state_dict(module.state_dict(), strict=True)
        hidden = torch.randn(1, 16, config.hidden_size)
        angles = torch.randn(1, 16, 16)
        positions = (angles.cos(), angles.sin())
        causal = torch.ones(1, 1, 16, 16, dtype=torch.bool).tril()
        custom = causal.clone()
        custom[..., 8:, :8] = False
        padding = causal.clone()
        padding[..., 13:] = False
        additive = torch.zeros_like(causal, dtype=torch.float32).masked_fill(~causal, torch.finfo(torch.float32).min)
        for mask, calls in ((causal, 1), (additive, 1), (custom, 0), (padding, 0)):
            with patch.object(module, "run_attention", wraps=module.run_attention) as attention:
                output = module(hidden, positions, attention_mask=mask)[0]
            self.assertEqual(attention.call_count, calls)
            expected = reference(hidden, positions, attention_mask=mask)[0]
            torch.testing.assert_close(output, expected)
        module.indexer_loss_coeff = 0.01
        with self.assertRaisesRegex(ValueError, "Indexer KL"):
            module(hidden, positions, attention_mask=padding)

    def test_masked_indexer(self) -> None:
        """Match HF block membership, ties, attention outputs and input gradients."""
        config = tiny_config().text_config
        config.sparse_attention = True
        module = Qwen4ExpTextDecoderLayer(config, 2).self_attn
        reference = hf.Qwen4ExpTextAttention(config, 2)
        reference.load_state_dict(module.state_dict(), strict=True)
        hidden = torch.randn(2, 29, config.hidden_size, requires_grad=True)
        angles = torch.randn(2, 29, 16)
        positions = (angles.cos(), angles.sin())
        padding = torch.ones(2, 1, 29, 29, dtype=torch.bool).tril()
        padding[0, :, :, 23:] = False
        padding[1, :, :, :3] = False
        padding[1, :, :, 7::5] = False
        document = padding.clone()
        document[:, :, 12:, :12] = False
        document[:, :, 8] = False
        additive = torch.zeros_like(document, dtype=hidden.dtype).masked_fill(~document, -torch.inf)
        additive[..., 15] = -0.5
        for mask in (padding, document, additive):
            expected = reference.indexer(hidden, positions, mask, None)
            with patch.object(hf.Qwen4ExpTextQSAIndexer, "forward", side_effect=AssertionError):
                actual = module.indexer(hidden, positions, mask, None)
                output = module(hidden, positions, attention_mask=mask, past_key_values=None)[0]
            torch.testing.assert_close(actual, expected)
            target = reference(hidden, positions, attention_mask=mask)[0]
            torch.testing.assert_close(output, target)
            upstream = torch.randn_like(output)
            torch.testing.assert_close(torch.autograd.grad(output, hidden, upstream)[0],
                                       torch.autograd.grad(target, hidden, upstream)[0])
        with torch.no_grad():
            for attention in (module, reference):
                attention.indexer.index_qk_proj.weight.zero_()
        torch.testing.assert_close(module.indexer(hidden, positions, padding, None),
                                   reference.indexer(hidden, positions, padding, None))
        padding[..., 11:] = False
        with patch.object(module.indexer, "project_raw", side_effect=AssertionError):
            torch.testing.assert_close(module.indexer(hidden, positions, padding, None), padding)

    def test_auto_residual_preserves_eager_cpu_results(self) -> None:
        """Automatic dispatch must follow the input device even when an NPU is available."""
        config = tiny_config().text_config
        self.addCleanup(ops.set_backends, ops.get_backends())
        for combine in (True, False):
            ops.set_backends({"gated_residual": "auto"})
            auto = build_residual(config, use_combine=combine)
            eager = hf.Qwen4ExpTextGatedResidual(config, use_combine=combine)
            eager.load_state_dict(auto.state_dict(), strict=True)
            inputs = torch.randn(2, 8, config.hidden_size * config.hc_count, requires_grad=True)
            expected = eager(inputs)
            actual = auto(inputs)
            self.assertEqual(ops.used_backends(), (("gated_residual", "standard", "native"),))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if combine:
                self.assertIs(actual[1], inputs)

    def test_cp_ple_halo(self) -> None:
        """Two shards must restore the padded PLE forward and gradients using just the left halo."""
        config = tiny_config().text_config
        index = config.ple_layer_ids[0] - 1
        module = Qwen4ExpTextDecoderLayer(config, index).ple
        width = module.short_conv_state_len + module.ple_embedding.context_len
        length = width + 5
        hidden = torch.randn(2, length * 2, config.hc_count * config.hidden_size, requires_grad=True)
        ids = torch.randint(1, config.vocab_size, hidden.shape[:2])
        mask = torch.ones_like(ids)
        mask[0, length - 3:length + 1] = 0
        ids[mask == 0] = config.eos_token_id
        expected = module(hidden, ids, None, conv_mask=mask)
        halo = torch.cat((hidden, mask.unsqueeze(-1)), -1)[:, length - width:length]
        outputs = []
        for rank in range(2):
            module.cp = Mock(size=2, rank=rank)
            with patch("hyper_parallel.models.qwen4_exp.modeling_qwen4_exp.exchange_convolution_halo",
                       return_value=halo if rank else torch.zeros_like(halo)) as exchange:
                outputs.append(module(hidden.chunk(2, 1)[rank], ids, None, conv_mask=mask.chunk(2, 1)[rank]))
            self.assertEqual(exchange.call_args.args[1], width)
            module.cp.gather_sequence.assert_not_called()
        actual = torch.cat(outputs, dim=1)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, hidden, grad)[0],
                                   torch.autograd.grad(expected, hidden, grad)[0])

    def test_cp_masked_query_rows(self) -> None:
        """Keep global key positions across padding, holes and a fully masked query shard."""
        config = tiny_config().text_config
        config.sparse_attention = True
        module = Qwen4ExpTextDecoderLayer(config, 2).self_attn
        hidden = torch.randn(2, 34, config.hidden_size, requires_grad=True)
        angles = torch.randn(2, 34, 16)
        positions = (angles.cos(), angles.sin())
        padding = torch.ones(2, 1, 34, 34, dtype=torch.bool).tril()
        padding[0, :, :, 29:] = False
        padding[1, :, :, :4] = False
        custom = padding.clone()
        custom[:, :, :17] = False
        custom[:, :, :, 6::7] = False
        additive = torch.zeros_like(custom, dtype=torch.float32).masked_fill(~custom, -torch.inf)
        for mask in (padding, custom, additive):
            module.cp = None
            expected = module(hidden, positions, mask)[0]
            keys = module.indexer.project_raw(hidden)[1].detach()
            bank = torch.cat(module.project_key_value(hidden, positions), dim=-1)
            outputs = []
            for rank, shard in enumerate(hidden.chunk(2, 1)):
                mesh = Mock(ndim=1)
                mesh.size.return_value = 2
                mesh.get_local_rank.return_value = rank
                module.cp = CPContext(mesh)
                with patch.object(module.cp, "gather_sequence", side_effect=[(keys, None), (bank, None)]) as gather:
                    outputs.append(module(shard, positions, mask)[0])
                self.assertEqual(gather.call_count, 2)
                self.assertEqual(gather.call_args.args[0].shape, bank.chunk(2, 1)[rank].shape)
            actual = torch.cat(outputs, dim=1)
            torch.testing.assert_close(actual, expected)
            grad = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, hidden, grad)[0],
                                       torch.autograd.grad(expected, hidden, grad)[0])

    def test_ple_dilation(self) -> None:
        """A partial last stride must not leak values between residue classes."""
        config = tiny_config().text_config
        index = config.ple_layer_ids[0] - 1
        module = Qwen4ExpTextDecoderLayer(config, index).ple.bfloat16()
        reference = hf.Qwen4ExpTextPLELayer(config, index, 0).bfloat16()
        reference.load_state_dict(module.state_dict(), strict=True)
        states = torch.randn(2, 17, config.hc_count * config.hidden_size, dtype=torch.bfloat16)
        result = module._short_conv(states, None)
        expected = reference._short_conv(states, None)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_public_api(self) -> None:
        """Expose each HF model and accept its positional and keyword arguments."""
        for name in hf.__all__:
            with self.subTest(model=name):
                candidate = inspect.signature(getattr(qwen4_exp_modeling, name).forward)
                reference = inspect.signature(getattr(hf, name).forward)
                # Both public spellings are exercised below. HF 5.19 exposes the previous name.
                expected = list(reference.parameters)
                if "past_key_values" in expected and "cache" in candidate.parameters:
                    expected[expected.index("past_key_values")] = "cache"
                self.assertEqual(list(candidate.parameters), expected)

    @patch.object(hf, "torch_chunk_gated_delta_rule", inspect.unwrap(hf.torch_chunk_gated_delta_rule))
    def test_causal_lm_embeddings_and_tuple(self) -> None:
        """Compare the text-only class, embedded inputs and tuple outputs with HF."""
        config = tiny_config().text_config
        candidate = qwen4_exp_modeling.Qwen4ExpForCausalLM(deepcopy(config))
        reference = hf.Qwen4ExpForCausalLM(config)
        reference.load_state_dict(convert_gdn_state(candidate.state_dict(), config, to_hf=True), strict=True)
        tokens = torch.arange(16).unsqueeze(0)
        expected = reference(tokens, labels=tokens, use_cache=False, return_dict=False)
        actual = candidate(
            inputs_embeds=candidate.get_input_embeddings()(tokens), ple_input_ids=tokens,
            labels=tokens, use_cache=False, return_dict=False,
        )
        self.assertIsInstance(actual, tuple)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_text_model_and_shifted_labels(self) -> None:
        """Both CP ranks must receive complete tokens before the shared decoder slices them."""
        config = tiny_config().text_config
        config.architectures = ["Qwen4ExpForCausalLM"]
        config.use_cache = False
        model = HyperAutoModelForCausalLM.from_config(
            config, model_init_dtype="float32", indexer_loss_coeff=0.01, attn_implementation="eager",
            validate_placement=False,
        )
        self.assertEqual(model.config.indexer_loss_coeff, 0.01)
        self.assertEqual(model.config.architectures, ["Qwen4ExpForCausalLM"])
        self.assertFalse(model.config.use_cache)
        self.assertIsInstance(model, qwen4_exp_modeling.Qwen4ExpForCausalLM)
        self.assertIsInstance(model.model, qwen4_exp_modeling.Qwen4ExpTextModel)
        ids = torch.arange(16).unsqueeze(0)
        source = {"input_ids": ids, "labels": ids + 1}
        for rank in (0, 1):
            batch = Qwen4ExpTextParallelBatch(
                source_type="offline", attention_mode="compressed", reset_position_ids=False,
                mesh_context=MeshContext(), device="cpu", tokenizer=None, pp_shared_data=False,
                data_config={"labels_are_shifted": True}, dataloader_context=DataLoaderParallelContext(
                    cp_rank=rank, cp_world_size=2,
                ),
            )
            inputs, targets = batch(iter([source]))
            torch.testing.assert_close(inputs["input_ids"], ids)
            torch.testing.assert_close(inputs["position_ids"], ids)
            torch.testing.assert_close(inputs["shift_labels"], ids + 1)
            torch.testing.assert_close(targets["shift_labels"], (ids + 1).chunk(2, dim=1)[rank])
            self.assertEqual(targets["loss_mask"].sum().item(), 8)
        output = model(**inputs, use_cache=False)
        expected = torch.nn.functional.cross_entropy(output.logits.flatten(0, 1), (ids + 1).flatten())
        torch.testing.assert_close(output.loss, expected)
        output.loss.backward()
        self.assertIsNotNone(model.model.embed_tokens.weight.grad)
        with self.assertRaisesRegex(ValueError, "Packed input"):
            model(ids, cu_seq_lens_q=(0, 8, 16), use_cache=False)

    def test_direct_training_components(self) -> None:
        """No recipe or post-construction rewrites are needed for the final training tree."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        self.assertIsNone(MODEL_SPEC.replacements)
        self.assertIsInstance(model.model.visual.patch_embed.proj, Qwen4ExpVisionPatchProjection)
        for index, layer in enumerate(model.model.language_model.layers):
            if layer.layer_type == "linear_attention":
                attention = layer.linear_attn
                self.assertIsInstance(attention, Qwen4ExpTextGatedDeltaNet)
                self.assertEqual(attention.layer_idx, index)
                self.assertEqual(attention.norm.activation, "sigmoid")
                self.assertEqual(get_family_build_info(attention).origin, "direct")
                self.assertNotIn("run_local_core", vars(attention))

    def test_gdn_context_selects_ulysses(self) -> None:
        """Select the CP implementation before creating communication groups."""
        config = tiny_config().text_config
        attention = build_gated_delta_net(config, 1, context={"cp_size": 2})
        self.assertIsInstance(attention, Qwen4ExpCPGatedDeltaNet)
        self.assertEqual(attention.layer_idx, 1)
        self.assertIsNone(attention.ulysses_degree)
        self.assertEqual(get_family_build_info(attention).origin, "direct")
        self.assertIs(type(attention).run_local_core, Qwen4ExpTextGatedDeltaNet.run_local_core)
        with self.assertRaisesRegex(ValueError, "divide"):
            build_gated_delta_net(config, 1, context={"cp_size": 3})

    def test_cache_argument_compatibility(self) -> None:
        """Both Transformers keyword spellings must reach the training-only cache guard."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        ids = torch.arange(16).unsqueeze(0)
        for module in (model, model.model.language_model):
            with self.subTest(module=type(module).__name__):
                current = module(ids, cache=None, use_cache=False, return_dict=False)
                previous = module(ids, past_key_values=None, use_cache=False, return_dict=False)
                torch.testing.assert_close(current, previous, atol=0, rtol=0)
                for keyword in ("cache", "past_key_values"):
                    with self.assertRaisesRegex(ValueError, "use_cache=False"):
                        module(ids, **{keyword: object()}, use_cache=False)

    def test_recipe_online_batch(self) -> None:
        """Keep media, positions and unshifted labels global before CP slices the fused embeddings."""
        config = load_training_config(Path(qwen4_exp.__file__).parent / "recipe" / "qwen4_exp.yaml")
        self.assertFalse(config.plan_overrides)
        self.assertEqual(config.ops["gated_residual"], "auto")
        self.assertGreater(config.training.epochs * config.training.max_steps, 0)
        target = config.dataloader.get_batch
        self.assertTrue(issubclass(target.callable, OmniParallelBatch))
        ids = torch.tensor([[502, 500, 503, 10, 11, 12]])
        source = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": ids.eq(500).int(),
            "labels": torch.tensor([[-100, -100, -100, -100, 11, 12]]),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.ones(4, 1536),
        }
        for rank in range(2):
            context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
            batch = target.build(mesh_context=MeshContext(), dataloader_context=context, device="cpu")
            inputs, loss = batch(iter([source]))
            torch.testing.assert_close(inputs, source)
            torch.testing.assert_close(loss["labels"], source["labels"])

    def test_recipe_indexer_requires_sparse_attention(self) -> None:
        """Reject an incompatible KL objective even when the checkpoint lacks training fields."""
        with TemporaryDirectory() as directory:
            config = tiny_config()
            for sparse, dropout in ((False, 0.0), (True, 0.1)):
                with self.subTest(sparse=sparse, dropout=dropout):
                    config.text_config.attention_dropout = dropout
                    config.save_pretrained(directory)
                    with self.assertRaisesRegex(ValueError, "Indexer KL requires"):
                        load_model(
                            directory, load_base_model=False, sparse_attention=sparse,
                            indexer_loss_coeff=0.01, local_files_only=True,
                        )

    def test_recipe_materialization(self) -> None:
        """Rebuild the recipe on meta twice and catch uninitialized router or draft weights."""
        recipe = Path(qwen4_exp.__file__).parent / "recipe" / "qwen4_exp.yaml"
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            first = _training_model(directory, recipe.name)
            torch.manual_seed(42)
            second = _training_model(directory, recipe.name)
        self.assertIsInstance(first, Qwen4ExpForConditionalGeneration)
        self.assertEqual(first.mtp_weight, 0.1)
        self.assertFalse(first.config.text_config.use_cache)
        self.assertTrue(first.config.text_config.sparse_attention)
        layers = first.model.language_model.layers
        self.assertIsInstance(layers[0].linear_attn, GatedDeltaNetModule)
        self.assertIsInstance(layers[0].mlp.experts, GroupedExpertsModule)
        self.assertEqual(layers[0].linear_attn.norm.activation, "sigmoid")
        self.assertTrue(torch.isfinite(first.model.language_model.rotary_emb.inv_freq).all())
        for name, value in first.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(value, second.get_parameter(name), rtol=0, atol=0)
                if name.endswith(("hc_norm.weight", "q_norm.weight", "k_norm.weight", "q_layernorm.weight",
                                  "k_layernorm.weight", "pre_fc_norm_hidden.weight", "pre_fc_norm_embedding.weight")):
                    torch.testing.assert_close(value, torch.zeros_like(value), rtol=0, atol=0)
        tokens = torch.arange(16).unsqueeze(0)
        output = first(tokens, labels=tokens)
        output.loss.backward()
        self.assertTrue(torch.isfinite(output.loss))
        self.assertGreater(first.mtp.fc_hidden.weight.grad.norm().item(), 0)

    def test_tensor_parallel_layouts(self) -> None:
        """Shard grouped heads, vocabulary and shared experts without splitting packed expert pairs."""
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            model = _training_model(directory)
        mesh = init_device_mesh("cpu", (1, 2, 1), mesh_dim_names=("dp", "tp", "cp"),
                                rank_list=(0, 1), init_backend=False)
        planner = ShardingPlanner()
        modules = planner.plan(model, mesh, tp_size=2, sequence_parallel=False).modules
        for name in ("model.language_model.embed_tokens", "lm_head"):
            self.assertEqual(modules[name].params["weight"]["tp"], Shard(0))
        layer = "model.language_model.layers.0."
        gdn = modules[layer + "linear_attn"]
        self.assertEqual(gdn.params["in_proj_qkv.weight"]["tp"], Shard(0))
        self.assertEqual(gdn.params["out_proj.weight"]["tp"], Shard(1))
        shared = modules[layer + "mlp.shared_expert"]
        for name in ("gate_proj.weight", "up_proj.weight"):
            self.assertEqual(shared.params[name]["tp"], Shard(0))
        self.assertEqual(shared.params["down_proj.weight"]["tp"], Shard(1))
        self.assertIsInstance(shared.out_src["output"]["tp"], Partial)
        self.assertIsInstance(shared.out_dst["output"]["tp"], Replicate)
        for axes in modules[layer + "mlp.experts"].params.values():
            self.assertIsInstance(axes.get("tp", Replicate()), Replicate)
        for sp, loss in ((True, False), (False, True), (True, True)):
            with self.subTest(sp=sp, loss=loss):
                modules = planner.plan(model, mesh, tp_size=2, sequence_parallel=sp, loss_parallel=loss).modules
                tokens = Shard(1) if sp else Replicate()
                self.assertEqual(modules[layer + "linear_attn"].out_dst["output"]["tp"], tokens)
                self.assertEqual(modules[layer + "mlp.shared_expert"].in_src["x"]["tp"],
                                 Shard(0) if sp else Replicate())
                self.assertEqual(modules["model.language_model.embed_tokens"].out_dst["output"]["tp"], Replicate())
                self.assertEqual(modules["lm_head"].out_dst["output"]["tp"], Shard(-1) if loss else Replicate())

    def test_tensor_parallel_extended_expert_parallel(self) -> None:
        """Do not reduce shared-expert outputs across ranks that process different tokens."""
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            model = _training_model(directory)
        mesh = init_device_mesh("cpu", (1, 1, 2), mesh_dim_names=("dp", "cp", "tp"),
                                rank_list=(0, 1), init_backend=False)
        modules = ShardingPlanner().plan(model, mesh, tp_size=2, ep_size=2, sequence_parallel=False).modules
        name = "model.language_model.layers.0.mlp"
        self.assertNotIn(name + ".shared_expert", modules)
        self.assertEqual(modules[name].in_dst["hidden_states"]["tp"], Shard(1))
        for projection in ("gate_proj", "up_proj", "down_proj"):
            leaf = modules[f"{name}.shared_expert.{projection}"]
            self.assertFalse(leaf.is_boundary)
            self.assertEqual(leaf.params["weight"], {})

    def test_encoder_parallel_training(self) -> None:
        """Compare the recipe, transport, multimodal RoPE, PLE and MTP against ordinary training."""
        recipe = Path(qwen4_exp.__file__).parent / "recipe" / "qwen4_exp.yaml"
        config = load_training_config(recipe)
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            candidate = _training_model(directory, recipe.name)
            reference = _training_model(directory)
        reference.load_state_dict(candidate.state_dict(), strict=True)
        runtime = single_card_runtime(candidate, packed_attention=True, projector_mode="sharded_dispatch",
                                      balance_cost="encoder_flops")
        get_batch = config.dataloader.get_batch.build(
            mesh_context=MeshContext(), dataloader_context=DataLoaderParallelContext(), device="cpu")
        get_batch.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        ids = torch.tensor([[10, 502, 500, 503, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]])
        source = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone(),
                      "pixel_values": torch.linspace(0, 1, 6144).reshape(4, -1),
                      "image_grid_thw": torch.tensor([[1, 2, 2]]), "mm_token_type_ids": ids.eq(500).int()}
        source["labels"][:, :4] = -100
        inputs, _ = get_batch(iter([source.copy()]))
        self.assertNotIn("pixel_values", inputs)
        self.assertTrue(inputs["encoder_parallel_plan"].active)
        self.assertIn("image_grid_thw", inputs)
        expected = reference(**source, use_cache=False)
        actual = candidate(**inputs, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits)
        torch.testing.assert_close(actual.loss, expected.loss)
        actual.loss.backward()
        expected.loss.backward()
        for name, param in candidate.named_parameters():
            with self.subTest(name=name):
                torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)
        mesh = init_device_mesh("cpu", (1, 1, 2), mesh_dim_names=("dp", "tp", "cp"),
                                rank_list=(0, 1), init_backend=False)
        sharding = ShardingPlanner().plan(candidate, mesh, tp_size=1, cp_size=2)
        self.assertIn("model.visual.blocks.0.attn", sharding.modules)
        runtime.mesh_context.cp_size = 2
        runtime.encoder_dp_size = 2
        for rank in range(2):
            runtime.encoder_dp_rank = rank
            runtime.mesh_context.cp_rank = rank
            context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
            loader = config.dataloader.get_batch.build(
                mesh_context=MeshContext(), dataloader_context=context, device="cpu")
            loader.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
            with patch.object(runtime, "finalize_plan", wraps=runtime.finalize_plan) as plan:
                inputs, targets = loader(iter([source]))
            items, layout = plan.call_args.args
            self.assertEqual(items[0].decoder_token_start, 2)
            self.assertEqual((layout.global_start, layout.global_stop), (8 * rank, 8 * (rank + 1)))
            self.assertNotIn("vlm_global_input_ids", inputs)
            for field in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw", "labels"):
                torch.testing.assert_close(inputs[field], source[field])
            torch.testing.assert_close(targets["labels"], source["labels"])
        text_ids = torch.arange(16).unsqueeze(0) + 10
        text = {"input_ids": text_ids, "attention_mask": torch.ones_like(text_ids), "labels": text_ids}
        runtime.encoder_dp_size = 1
        runtime.encoder_dp_rank = 0
        runtime.mesh_context.cp_size = 1
        runtime.mesh_context.cp_rank = 0
        text_inputs, _ = get_batch(iter([text.copy()]))
        self.assertFalse(text_inputs["encoder_parallel_plan"].active)
        torch.testing.assert_close(candidate(**text_inputs).logits, reference(**text).logits)

    @patch.object(hf, "torch_chunk_gated_delta_rule", inspect.unwrap(hf.torch_chunk_gated_delta_rule))
    def test_multimodal_hf_forward_and_gradients(self) -> None:
        """Match independent HF logits, auxiliary loss and all backbone gradients."""
        config = tiny_config()
        candidate = Qwen4ExpForConditionalGeneration(deepcopy(config))
        reference = HFModel(deepcopy(config))
        source = convert_gdn_state(candidate.state_dict(), config.text_config, to_hf=True)
        reference.load_state_dict(source, strict=True)
        ids = torch.tensor([[10, 502, 500, 503, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]])
        mask = torch.ones_like(ids)
        mask[:, 0] = 0
        labels = ids.clone()
        labels[:, :4] = -100
        pixels = torch.linspace(0, 1, 6144).reshape(4, -1)
        options = {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": ids.eq(500).int(),
            "use_cache": False,
            "output_router_logits": True,
            "output_hidden_states": True,
        }
        expected, actual = reference(**options), candidate(**options)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.aux_loss, expected.aux_loss, atol=2e-6, rtol=2e-5)
        self.assertEqual(len(actual.hidden_states), len(expected.hidden_states))
        for actual_hidden, expected_hidden in zip(actual.hidden_states, expected.hidden_states):
            torch.testing.assert_close(actual_hidden, expected_hidden, atol=2e-6, rtol=2e-5)
        expected.loss.backward()
        actual.loss.backward()
        gradients = {name: parameter.grad for name, parameter in candidate.named_parameters()}
        gradients = convert_gdn_state(gradients, config.text_config, to_hf=True)
        for name, parameter in reference.named_parameters():
            gradient = gradients[name]
            with self.subTest(parameter=name):
                if parameter.grad is None:
                    self.assertIsNone(gradient)
                else:
                    self.assertIsNotNone(gradient)
                    torch.testing.assert_close(
                        gradient, parameter.grad, atol=3e-6, rtol=3e-4
                    )

    @torch.no_grad()
    def test_repeated_meta_initialization_with_mtp(self) -> None:
        """Feature: Repeated initialization of Qwen4-Exp with a prediction layer.
        Description: Poison two consecutive allocations and replay the same CPU seed.
        Expectation: Only PLE starts with a zero convolution and all parameters reproduce.
        """
        config = tiny_config()
        config.hp_mtp_loss_weight = 0.1
        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(config)
        first = None
        for _ in range(2):
            model.to_empty(device="cpu")
            for parameter in model.parameters():
                parameter.fill_(torch.nan)
            torch.manual_seed(37)
            with patch.object(GatedDeltaNetModule, "reset_parameters") as gdn_reset, \
                    patch.object(GroupedExpertsModule, "reset_parameters") as expert_reset:
                _initialize_model_weights(model)
            gdn_reset.assert_not_called()
            expert_reset.assert_not_called()
            layers = model.model.language_model.layers
            ple = layers[config.text_config.ple_layer_ids[0] - 1].ple
            self.assertEqual(ple.conv1d.weight.count_nonzero().item(), 0)
            gdn = layers[0].linear_attn
            self.assertGreater(gdn.conv1d.weight.count_nonzero().item(), 0)
            torch.testing.assert_close(gdn.dt_bias, torch.ones_like(gdn.dt_bias))
            weights = {name: p.clone() for name, p in model.named_parameters()}
            for name, weight in weights.items():
                self.assertTrue(torch.isfinite(weight).all(), name)
            if first is not None:
                torch.testing.assert_close(weights, first, rtol=0, atol=0)
            first = weights

    def test_mtp_matches_independent_draft(self) -> None:
        """Retain the HF draft equation and gradient through the explicit streams."""
        config = tiny_config()
        config.hp_mtp_loss_weight = 0.1
        model = Qwen4ExpForConditionalGeneration(config)
        draft = deepcopy(model.mtp.config)
        width = draft.hidden_size
        reference = torch.nn.Module()
        reference.pre_fc_norm_hidden = hf.Qwen4ExpTextRMSNorm(width * draft.hc_count, eps=draft.rms_norm_eps)
        reference.pre_fc_norm_embedding = hf.Qwen4ExpTextRMSNorm(width, eps=draft.rms_norm_eps)
        reference.fc_embedding = torch.nn.Linear(width, width, bias=False)
        reference.fc_hidden = torch.nn.Linear(width, width, bias=False)
        reference.layers = torch.nn.ModuleList([hf.Qwen4ExpTextDecoderLayer(draft, 0)])
        reference.hyper_connection_mixer = hf.Qwen4ExpTextGatedResidual(draft, use_combine=False)
        reference.rotary_emb = hf.Qwen4ExpTextRotaryEmbedding(draft)
        reference.load_state_dict(model.mtp.state_dict(), strict=True)
        hidden = torch.randn(1, 16, 256)
        embedding = torch.randn(1, 16, 64)
        positions = torch.arange(16).view(1, 1, -1).expand(3, -1, -1)
        mask = torch.ones(1, 1, 16, 16, dtype=torch.bool).tril()
        token = reference.fc_embedding(reference.pre_fc_norm_embedding(embedding))
        streams = reference.pre_fc_norm_hidden(hidden).split(width, dim=-1)
        fused = torch.cat([reference.fc_hidden(stream) + token for stream in streams], dim=-1)
        rope = reference.rotary_emb(fused, positions)
        expected = reference.hyper_connection_mixer(reference.layers[0](fused, rope, attention_mask=mask))
        actual = model.mtp(hidden, embedding, positions, mask)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for name, parameter in reference.named_parameters():
            with self.subTest(parameter=name):
                gradient = model.mtp.get_parameter(name).grad
                if parameter.grad is None:
                    self.assertIsNone(gradient)
                else:
                    torch.testing.assert_close(gradient, parameter.grad, atol=2e-6, rtol=3e-4)

    def test_bf16_expert_slot_order(self) -> None:
        """Match HF's slot-first expert rows and restore the original token-first route positions."""
        experts = Qwen4ExpTextSparseMoeBlock(tiny_config().text_config).experts
        hidden = torch.arange(3, dtype=torch.bfloat16).unsqueeze(1)
        routes = torch.tensor([[2, 1], [1, 0], [0, 2]])
        packed, ids, counts, _, inverse = experts.permute(hidden, routes, torch.ones_like(routes, dtype=hidden.dtype))
        torch.testing.assert_close(packed, hidden[[2, 1, 1, 0, 0, 2]], atol=0, rtol=0)
        torch.testing.assert_close(ids[inverse], routes.flatten(), atol=0, rtol=0)
        torch.testing.assert_close(packed[inverse], hidden.repeat_interleave(2, dim=0), atol=0, rtol=0)
        torch.testing.assert_close(counts, routes.flatten().bincount(minlength=experts.config.num_experts))

    def test_moe_context_parallel_slice(self) -> None:
        """Handle non-contiguous CP chunks with several examples on a TP rank."""
        config = tiny_config().text_config
        model = Qwen4ExpTextSparseMoeBlock(config)
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.02)
        chunk = torch.randn(4, 16, config.hidden_size)[:, :8].requires_grad_()
        self.assertFalse(chunk.is_contiguous())
        dense = chunk.detach().contiguous().requires_grad_()
        expected, actual = model(dense), model(chunk)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(chunk.grad, dense.grad, atol=0, rtol=0)

    def test_bf16_moe_shared_branch_gradients(self) -> None:
        """Preserve BF16 accumulation through shared, routed and router branches."""
        config = tiny_config().text_config
        reference = HFMoE(config).bfloat16()
        candidate = Qwen4ExpTextSparseMoeBlock(config).bfloat16()
        for parameter in reference.parameters():
            torch.nn.init.normal_(parameter, std=0.02)
        candidate.load_state_dict(reference.state_dict(), strict=True)
        hidden = torch.randn(1, 16, config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        expected, actual = reference(hidden), candidate(other)
        gradient = torch.randn_like(expected)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(other.grad, hidden.grad, atol=0, rtol=0)
        for name, parameter in reference.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(candidate.get_parameter(name).grad, parameter.grad, atol=0, rtol=0)

    def test_saved_checkpoint_roundtrip(self) -> None:
        """Load HF expert and PLE shards, then export the trained layout back to the unmodified HF class."""
        native = HFModel(tiny_config())
        expected = convert_gdn_state(native.state_dict(), native.config.text_config)
        with TemporaryDirectory() as directory, TemporaryDirectory() as exported:
            native.save_pretrained(directory)
            direct = Qwen4ExpForConditionalGeneration.from_pretrained(directory, local_files_only=True)
            torch.testing.assert_close(direct.state_dict(), expected, atol=0, rtol=0)
            model = HyperAutoModelForImageTextToText.from_pretrained(
                directory, model_init_dtype="float32", local_files_only=True
            )
            self.assertIsInstance(model, Qwen4ExpForConditionalGeneration)
            torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)
            self.assertTrue(CheckpointManager(model).save_pretrained(exported))
            restored = HFModel.from_pretrained(exported, local_files_only=True)
            torch.testing.assert_close(restored.state_dict(), native.state_dict(), atol=0, rtol=0)

    def test_model_owned_checkpoint_mapping(self) -> None:
        """Feature: Standalone checkpoint loading.
        Description: Pass the model's rules to the unmodified DCP reader.
        Expectation: GDN rows, experts and n-gram tables reproduce the original HF state.
        """
        native = HFModel(tiny_config())
        candidate = Qwen4ExpForConditionalGeneration(tiny_config())
        self.assertIs(type(candidate).config_class, Qwen4ExpConfig)
        self.assertIsInstance(candidate.config, Qwen4ExpConfig)
        self.assertIs(native.config_class, Qwen4ExpConfig)
        with TemporaryDirectory() as directory:
            native.save_pretrained(directory)
            load_hf_checkpoint(candidate, directory, weights_mapping=model_weight_mapping(candidate))
        restored = convert_gdn_state(candidate.state_dict(), candidate.config.text_config, to_hf=True)
        torch.testing.assert_close(restored, native.state_dict(), atol=0, rtol=0)

    def test_fresh_model_exports_hf_layout(self) -> None:
        """Export from scratch without relying on conversions cached during pretrained loading."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = HFModel.from_pretrained(directory, local_files_only=True)
            expected = convert_gdn_state(model.state_dict(), model.config.text_config, to_hf=True)
            torch.testing.assert_close(restored.state_dict(), expected, atol=0, rtol=0)

    def test_cached_inference_is_explicitly_rejected(self) -> None:
        """Training components must not silently return incorrect cached decoding."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        with self.assertRaisesRegex(ValueError, "cache"):
            model(input_ids=torch.tensor([[10, 11]]), use_cache=True)

    def test_patch_projection_matches_conv3d(self) -> None:
        """Preserve complete-patch convolution outputs and input/parameter gradients."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                # Quantize identical weights, then use FP32 convolution as the accumulation oracle.
                reference = torch.nn.Conv3d(3, 64, (2, 16, 16), stride=(2, 16, 16)).to(dtype).float()
                candidate = Qwen4ExpVisionPatchProjection(3, 64, (2, 16, 16)).to(dtype)
                candidate.load_state_dict(reference.state_dict(), strict=True)
                patches = torch.randn(4, 3, 2, 16, 16, dtype=dtype, requires_grad=True)
                other = patches.detach().clone().requires_grad_()
                expected, actual = reference(patches.float()), candidate(other)
                gradient = torch.randn_like(actual) / actual.numel()
                expected.backward(gradient.float())
                actual.backward(gradient)
                pairs = [(actual, expected), (other.grad, patches.grad)]
                pairs.extend(
                    (candidate.get_parameter(name).grad, parameter.grad)
                    for name, parameter in reference.named_parameters()
                )
                for index, (value, oracle) in enumerate(pairs):
                    if dtype == torch.float32:
                        torch.testing.assert_close(value, oracle, atol=2e-6, rtol=2e-5)
                    else:
                        error = value.float() - oracle.float()
                        relative_error = error.norm() / oracle.float().norm().clamp_min(1e-12)
                        self.assertLessEqual(relative_error.item(), 0.004)
                        if index > 0:
                            self.assertLessEqual(error.abs().max().item(), 2e-4)
        with self.assertRaisesRegex(ValueError, "complete"):
            candidate(torch.zeros(1, 3, 2, 32, 16, dtype=dtype))

    def test_load_model_modes(self) -> None:
        """Exercise multimodal loading, including force_hf."""
        config = tiny_config()
        with TemporaryDirectory() as directory:
            HFModel(config).save_pretrained(directory)
            setup = DistributedSetup()
            options = {"local_files_only": True, "model_init_dtype": "float32", "distributed_setup": setup}
            multimodal = load_model(directory, load_base_model=True, mtp_loss_weight=0.0, **options)
            self.assertIsInstance(multimodal, Qwen4ExpForConditionalGeneration)
            self.assertEqual(multimodal.config.hp_mtp_loss_weight, 0.0)
            self.assertEqual(multimodal.config._attn_implementation, "sdpa")  # pylint: disable=protected-access
            native = load_model(directory, load_base_model=True, force_hf=True, **options)
            self.assertIs(type(native), HFModel)

    def test_load_model_reuses_configured_hf_config_for_all_sources(self) -> None:
        """Preserve config overrides and training switches for Hub ids and local directories."""
        overrides = {"text_config": {"hidden_size": 256}}
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            for source in ("demo-org/demo-model", directory):
                with self.subTest(source=source):
                    loaded = tiny_config()
                    config_patch = (
                        patch.object(qwen4_exp_modeling.AutoConfig, "from_pretrained", return_value=loaded)
                        if source == "demo-org/demo-model" else None
                    )
                    if config_patch is not None:
                        config_patch.start()
                    try:
                        with patch.object(
                            qwen4_exp_modeling.HyperAutoModelForImageTextToText, "from_pretrained"
                        ) as loader:
                            load_model(
                                source, load_base_model=True, mtp_loss_weight=0.1,
                                indexer_loss_coeff=0.2, config=overrides,
                            )
                    finally:
                        if config_patch is not None:
                            config_patch.stop()
                    self.assertEqual(loader.call_args.args[0], source)
                    effective = loader.call_args.kwargs["config"]
                    if config_patch is not None:
                        self.assertIs(effective, loaded)
                    self.assertFalse(loader.call_args.kwargs["force_hf"])
                    self.assertEqual(effective.hp_mtp_loss_weight, 0.1)
                    self.assertEqual(effective.text_config.hidden_size, 256)
                    self.assertEqual(effective.text_config.indexer_loss_coeff, 0.2)
                    self.assertTrue(effective.text_config.sparse_attention)
                    self.assertFalse(effective.text_config.use_cache)

    def test_load_model_final_config_matches_overrides_for_all_sources(self) -> None:
        """Final models keep MTP, indexer and nested width overrides for Hub ids and local directories."""
        overrides = {"text_config": {"hidden_size": 128}}
        loaded = tiny_config()
        with TemporaryDirectory() as directory:
            checkpoint_config = tiny_config()
            checkpoint_config.text_config.hidden_size = 128
            checkpoint_config.hp_mtp_loss_weight = 0.1
            Qwen4ExpForConditionalGeneration(checkpoint_config).save_pretrained(directory)
            options = {
                "local_files_only": True,
                "model_init_dtype": "float32",
                "distributed_setup": DistributedSetup(),
                "mtp_loss_weight": 0.1,
                "indexer_loss_coeff": 0.2,
                "config": overrides,
            }
            local_model = load_model(directory, load_base_model=True, **options)
            with patch.object(
                qwen4_exp_modeling.AutoConfig, "from_pretrained", return_value=loaded
            ), patch.object(
                model_builder, "_materialize_and_load_model",
                side_effect=lambda model, **_: model.to_empty(device="cpu"),
            ):
                hub_model = load_model("demo-org/demo-model", load_base_model=True, **options)
        for source, model in (("local", local_model), ("hub", hub_model)):
            with self.subTest(source=source):
                self.assertIsInstance(model, Qwen4ExpForConditionalGeneration)
                self.assertEqual(model.config.hp_mtp_loss_weight, 0.1)
                self.assertEqual(model.config.text_config.indexer_loss_coeff, 0.2)
                self.assertEqual(model.config.text_config.hidden_size, 128)

    def test_force_hf_skips_sharding_planner(self) -> None:
        """Native HF single-card loading must not enter the HP sharding planner."""
        with TemporaryDirectory() as directory:
            HFModel(tiny_config()).save_pretrained(directory)
            setup = DistributedSetup(mesh_context=MeshContext(device_mesh=object()))
            with patch.object(ShardingPlanner, "plan", side_effect=AssertionError("unexpected planner call")):
                model = load_model(
                    directory, force_hf=True, load_base_model=True, model_init_dtype="float32",
                    distributed_setup=setup, local_files_only=True,
                )
            self.assertIs(type(model), HFModel)
