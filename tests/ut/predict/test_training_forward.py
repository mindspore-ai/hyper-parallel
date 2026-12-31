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
"""Compare complete-prefix prediction with the actual training batch and forward."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import ops
from hyper_parallel.core.distributed_checkpoint import save
from hyper_parallel.data.batching import RuntimeInputAdapter, RuntimeInputContext, TextParallelBatch
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.infer import GenerationConfig, generate
from hyper_parallel.infer.predict import Predictor
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.target import Target
from hyper_parallel.trainer.predict import build_predictor
from tests.common.deepseek_v41_pipeline import make_config
from tests.ut.predict.test_predictor import Tokenizer


_MODELS = Path(__file__).resolve().parents[3] / "hyper_parallel/models"
_RECIPE = _MODELS / "deepseek_v41/recipe/train_deepseek_v41_online.yaml"


def _batch(**kwargs) -> TextParallelBatch:
    """Build a single-device text runtime without a loader."""
    return TextParallelBatch(
        mesh_context=None, device="cpu", tokenizer=SimpleNamespace(eod=9), data_config={},
        dataloader_context=DataLoaderParallelContext(), pp_shared_data=False, **kwargs,
    )


class _Extension(RuntimeInputAdapter):
    """Inject an input unknown to the generation engine."""

    def build_runtime_inputs(
            self, *, batch: Mapping[str, Any], context: RuntimeInputContext,
    ) -> dict[str, torch.Tensor]:
        """Derive test features from the current token prefix."""
        return {"features": batch["input_ids"] + 1}


class _TrainingModel(torch.nn.Module):
    """Take only training fields, with no cache arguments or generation methods."""

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(16))
        self.prefixes = []

    def forward(
            self, input_ids: torch.Tensor, position_ids: torch.Tensor,
            attention_mask: torch.Tensor, features: torch.Tensor,
    ) -> SimpleNamespace:
        """Make next-token selection depend on the shared input extension."""
        self.prefixes.append((input_ids.clone(), position_ids, attention_mask))
        return SimpleNamespace(logits=torch.nn.functional.one_hot(features, 16) + self.bias)


def _custom_recipe():
    """Configure the standalone factory with a custom model and dense inputs."""
    config = load_training_config(_RECIPE)
    config.ops = {"swiglu": "native"}
    config.plan_overrides = []
    config.checkpoint.restore_from = None
    config.model = Target(_TrainingModel, target_path="tests.TrainingModel")
    config.dataloader.get_batch = config.dataloader.get_batch.replace(
        attention_mode="dense", runtime_input_adapter=Target(_Extension, target_path="tests.Extension"),
    )
    return config


class TestPredictionInputs(unittest.TestCase):
    """Guard shared dense and compact input contracts."""

    def test_dense_masks_and_positions(self) -> None:
        """Feature: Training input construction.
        Description: Compare explicit packed boundaries and indexed EOD resets.
        Expectation: Positions, dense masks and sliding windows match training.
        """
        ids = torch.tensor([[2, 9, 3, 4], [3, 3, 9, 4]])
        boundaries = torch.tensor([0, 2, 4, 7, 8], dtype=torch.int32)
        for source in ("online", "offline"):
            runtime = _batch(source_type=source, reset_position_ids=True, reset_attention_mask=True, sliding_window=1)
            fields = {"cu_seq_lens": boundaries} if source == "online" else {}
            train, _ = runtime(iter([{"input_ids": ids, "labels": ids, **fields}]))
            predict = runtime.build_prediction_inputs(ids, **fields)
            self.assertEqual(set(predict), {"input_ids", "position_ids", "attention_mask", "swa_mask"})
            for key, value in predict.items():
                torch.testing.assert_close(value, train[key])
            self.assertEqual(predict["position_ids"].tolist(), [[0, 1, 0, 1], [0, 1, 2, 0]])
            self.assertFalse(predict["attention_mask"][0, 0, 2, 1])
            with self.assertRaisesRegex(ValueError, "row boundary"):
                runtime.build_prediction_inputs(ids, cu_seq_lens=torch.tensor([0, 8]))

    def test_plain_predictor_has_no_recipe_injection(self) -> None:
        """Feature: Standalone predictor construction.
        Description: Instantiate the original predictor with a model exposing a batch factory.
        Expectation: No implicit factory call or injection of a training runtime or mesh.
        """
        model = _TrainingModel()
        with patch.object(type(model), "build_prediction_batch", create=True) as factory:
            Predictor(model, Tokenizer())
            factory.assert_not_called()
        for name in ("get_batch", "mesh_context"):
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                Predictor(model, Tokenizer(), **{name: object()})

    def test_variable_lengths_and_custom_fields(self) -> None:
        """Feature: Custom model inputs.
        Description: Generate from mixed prompt lengths with a runtime adapter.
        Expectation: Only equal widths share a batch and each prefix receives updated features.
        """
        predictor = build_predictor(
            _custom_recipe(), tokenizer=Tokenizer(), device="cpu", batch_size=3, bucket_by_length=True,
        )
        model = predictor.model
        results = predictor.predict(["1 2", "2", "2 3"], max_new_tokens=2)
        self.assertEqual([r["generated_text"] for r in results], ["3 4", "3 4", "4 5"])
        self.assertEqual([p[0].tolist() for p in model.prefixes],
                         [[[2]], [[2, 3]], [[1, 2], [2, 3]], [[1, 2, 3], [2, 3, 4]]])
        for ids, positions, mask in model.prefixes:
            torch.testing.assert_close(positions, torch.arange(ids.size(1)).expand_as(ids))
            self.assertEqual(mask.shape, (ids.size(0), 1, ids.size(1), ids.size(1)))
        self.assertFalse(model.training)
        with self.assertRaisesRegex(ValueError, "use_cache=False"):
            predictor.predict("1", use_cache=True)
        with self.assertRaisesRegex(ValueError, "unpadded"):
            generate(model, torch.tensor([[0, 2]]), GenerationConfig(use_cache=False),
                     attention_mask=torch.tensor([[0, 1]]), prepare_inputs=predictor.get_batch.build_prediction_inputs)

    def test_training_recipe_and_checkpoint(self) -> None:
        """Feature: Weights-only prediction.
        Description: Load a complete DCP model from a step path and the latest checkpoint.
        Expectation: Restored logits use the saved weights without building a dataset or optimizer.
        """
        with TemporaryDirectory() as directory:
            config = load_training_config(_RECIPE, [f"--checkpoint.checkpoint_dir={directory}"])
            previous = ops.get_backends()
            config.ops = {"swiglu": "native"}
            config.plan_overrides = []
            config.checkpoint.restore_from = None
            with self.assertRaisesRegex(ValueError, "load_base_model"):
                build_predictor(config, tokenizer=Tokenizer(), device="cpu")
            config = _custom_recipe()
            config.checkpoint.checkpoint_dir = directory
            config.checkpoint.restore_from = "LATEST"
            with self.assertRaisesRegex(FileNotFoundError, "No complete checkpoint"):
                build_predictor(config, tokenizer=Tokenizer(), device="cpu")
            weights = torch.arange(16, dtype=torch.float32) * 2
            step = Path(directory) / "global_step_2"
            with (patch("torch.distributed.get_rank", return_value=0),
                  patch("torch.distributed.get_world_size", return_value=1),
                  patch("torch.distributed.barrier")):
                save({"model": {"bias": weights}, "optimizer": {"ignored": weights.clone()}},
                     checkpoint_id=str(step))
            for path in ("LATEST", str(step)):
                config.checkpoint.restore_from = path
                predictor = build_predictor(config, tokenizer=Tokenizer(), device="cpu")
                torch.testing.assert_close(predictor.model.bias, weights)
                self.assertEqual(ops.get_backends(), previous)
                self.assertEqual(predictor.predict("2", max_new_tokens=1)[0]["generated_text"], "15")
                self.assertEqual(ops.get_backends(), previous)


class TestDeepseekV41Forward(unittest.TestCase):
    """Check V4.1 inputs and logits with actual Engram and both rotary embeddings."""

    def setUp(self) -> None:
        """Build a full-depth CPU fixture with deterministic compressor biases."""
        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            recipe = load_training_config(_RECIPE)
            recipe.ops = {}
            recipe.plan_overrides = []
            recipe.checkpoint.restore_from = None
            recipe.model = Target(
                DeepseekV41ForCausalLM, target_path="tests.DeepseekV41ForCausalLM", config=make_config(directory),
            )
            self.predictor = build_predictor(recipe, tokenizer=Tokenizer(), device="cpu", batch_size=2)
            self.model = self.predictor.model
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name.endswith("position_bias"):
                    param.zero_()
        self.runtime = recipe.dataloader.get_batch.build(
            mesh_context=None, device="cpu", tokenizer=self.predictor.tokenizer, pp_shared_data=False,
            dataloader_context=DataLoaderParallelContext(), data_config=recipe.dataset.data_config,
        )

    def _compare(self, prompts, steps):
        """Capture each prediction and replay its exact logical rows in training mode."""
        observed = []

        def record(module: torch.nn.Module, _args: tuple, kwargs: dict[str, Any], output: Any) -> None:
            """Capture the actual model call before sampling."""
            self.assertFalse(module.training or torch.is_grad_enabled() or kwargs["use_cache"])
            self.assertFalse({"labels", "shift_labels", "past_key_values"}.intersection(kwargs))
            observed.append((kwargs, output.logits.detach()))

        self.model.train()
        with self.model.register_forward_hook(record, with_kwargs=True), patch(
                "hyper_parallel.infer.generation._build_prefill_mask", side_effect=AssertionError):
            records = self.predictor.predict(prompts, max_new_tokens=steps, eos_token_id=None, do_sample=False)
        self.assertTrue(self.model.training)
        self.assertEqual(len(observed), steps)
        generated = [[] for _ in prompts]
        for step, (inputs, scores) in enumerate(observed):
            ids = inputs["input_ids"].reshape(len(prompts), -1)
            self.assertEqual(ids.size(1), 8 + step)
            boundaries = torch.arange(0, ids.numel() + 1, ids.size(1), dtype=torch.int32)
            train, _ = self.runtime(iter([{"input_ids": ids, "labels": ids, "cu_seq_lens": boundaries}]))
            self.assertIsNone(inputs["attention_mask"])
            self.assertIsNone(train["attention_mask"])
            torch.testing.assert_close(inputs["position_ids"], train["position_ids"])
            torch.testing.assert_close(inputs["packed_seq_params"].cu_seq_lens, boundaries)
            expected = self.model(**train, use_cache=False).logits.detach()
            self.assertTrue(torch.isfinite(scores).all())
            torch.testing.assert_close(scores, expected, rtol=0, atol=0)
            next_tokens = expected.reshape(*ids.shape, -1)[:, -1].argmax(-1)
            for row, token in enumerate(next_tokens.tolist()):
                generated[row].append(token)
        self.assertEqual([item["generated_text"] for item in records],
                         [self.predictor.tokenizer.decode(row) for row in generated])
        return observed[0][1]

    def test_shared_forward(self) -> None:
        """Feature: DeepSeek V4.1 forward parity.
        Description: Compare multiple steps and then change RoPE and Engram.
        Expectation: Both changes affect prediction and training logits identically.
        """
        prompts = ["1 2 3 4 5 6 7 8"]
        baseline = self._compare(prompts, 3)
        with torch.no_grad():
            for rotary in self.model.model.rotary_emb.values():
                rotary.inv_freq.mul_(0.6)
        rotary_scores = self._compare(prompts, 1)
        self.assertFalse(torch.equal(baseline, rotary_scores))
        with torch.no_grad():
            for layer in (1, 14):
                self.model.model.layers[layer].engram.embed.weight.zero_()
        self.assertFalse(torch.equal(rotary_scores, self._compare(prompts, 1)))

    def test_packed_rows(self) -> None:
        """Feature: Compact attention.
        Description: Replay two packed rows at even and odd prefix lengths.
        Expectation: Training and prediction agree on boundaries, logits and next tokens.
        """
        self._compare(["1 2 3 4 5 6 7 8", "8 7 6 5 4 3 2 1"], 2)
