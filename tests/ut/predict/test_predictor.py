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
"""In-memory request validation, batching, and generation contracts."""

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import GenerationConfig, PretrainedConfig

from hyper_parallel.infer import generate
import hyper_parallel.infer.predict as predict_package
from hyper_parallel.infer.predict import Predictor
from hyper_parallel.infer.predict.batching import EncodedRequest, encode_requests, plan_batches
from hyper_parallel.infer.predict.types import PredictionRequest, normalize_requests
from tests.ut.infer.test_generation import IncrementModel as EngineIncrementModel


class IncrementModel(EngineIncrementModel):
    """Add a real HF generation configuration to the deterministic engine fixture."""

    def __init__(self):
        super().__init__()
        self.generation_config = GenerationConfig(eos_token_id=6, pad_token_id=6)


class Tokenizer:
    """Encode numeric prompts and a visible generation prefix for chat tests."""

    eos_token_id = pad_token_id = 6
    chat_template = "tokenizer-template"

    def encode(self, text: str, **kwargs: object) -> list[int]:
        """Map whitespace-separated integers to token IDs."""
        del kwargs
        return [int(word) for word in text.split()]

    def apply_chat_template(self, messages: list[dict], **kwargs: object) -> list[int]:
        """Represent history length and require the assistant generation prefix."""
        if not kwargs["add_generation_prompt"]:
            raise AssertionError("generation prompt must be enabled")
        return [len(messages), 3]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        """Render token IDs while optionally removing the special token."""
        return " ".join(str(token) for token in tokens if not skip_special_tokens or token != 6)


class UniformModel(IncrementModel):
    """Give every vocabulary token equal probability to exercise the supplied RNG."""

    def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        """Return uniform logits without a cache."""
        del kwargs
        return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 10), device=input_ids.device))


class TestGenerationParameters(unittest.TestCase):
    """Prediction validates the effective HF parameters before model execution."""

    def test_sampling_values_are_validated(self):
        """Reject wrong types and invalid numeric ranges before forward."""
        invalid = ({"max_new_tokens": -1}, {"max_new_tokens": True}, {"max_new_tokens": 1.5},
                   {"top_k": -1}, {"top_k": True}, {"temperature": float("nan")},
                   {"temperature": 0}, {"top_p": 2}, {"top_p": 0},
                   {"repetition_penalty": float("inf")}, {"repetition_penalty": False},
                   {"do_sample": 1}, {"use_cache": "yes"}, {"max_length": 0}, {"max_length": True})
        model = IncrementModel()
        predictor = Predictor(model, Tokenizer())
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                predictor.predict("1", **values)
        self.assertEqual(model.calls, 0)

    def test_special_token_values_are_validated(self):
        """EOS accepts a nonempty integer list; PAD accepts only one nonnegative integer."""
        invalid = ({"eos_token_id": []}, {"eos_token_id": [2, True]}, {"eos_token_id": (2, 3)},
                   {"eos_token_id": -1}, {"pad_token_id": -1}, {"pad_token_id": True},
                   {"pad_token_id": [2]}, {"pad_token_id": 2.5})
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                Predictor(IncrementModel(), Tokenizer()).predict("1", **values)
        rows = Predictor(IncrementModel(), Tokenizer()).predict("1", eos_token_id=[0, 2], pad_token_id=0)
        self.assertEqual(rows[0]["generated_tokens"], 1)

    def test_enabled_unsupported_features_and_unknown_keys_are_rejected(self):
        """Do not silently ignore HF algorithms and misspelled generation parameters."""
        invalid = ({"num_beams": 2}, {"num_return_sequences": 2}, {"min_length": 2}, {"min_new_tokens": 1},
                   {"stop_strings": ["stop"]}, {"forced_eos_token_id": 6}, {"suppress_tokens": [3]},
                   {"bad_words_ids": [[3]]}, {"cache_implementation": "static"}, {"return_dict_in_generate": True},
                   {"no_repeat_ngram_size": 2}, {"top_h": 0.8}, {"temperaturee": 0.8}, {"rng": None})
        model = IncrementModel()
        predictor = Predictor(model, Tokenizer())
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                predictor.predict("1", **values)
        self.assertEqual(model.calls, 0)
        model.generation_config.num_beams = 2
        with self.assertRaisesRegex(ValueError, "num_beams"):
            Predictor(model, Tokenizer()).predict("1")

    def test_neutral_hf_defaults_and_metadata_are_accepted(self):
        """Default one-beam/one-result settings must not reject ordinary model configs."""
        config = GenerationConfig(eos_token_id=6, pad_token_id=6, bos_token_id=1, num_beams=1,
                                  num_return_sequences=1, min_length=0, length_penalty=1.0)
        rows = Predictor(IncrementModel(), Tokenizer(), config).predict(
            "3", return_dict_in_generate=False, output_scores=False,
        )
        self.assertEqual(rows[0]["generated_text"], "4 5")


class TestPredictor(unittest.TestCase):
    """Execute the leaf API without Trainer, files, or distributed services."""

    @staticmethod
    def predictor(**kwargs: object) -> Predictor:
        """Create a deterministic predictor with a small padded-token budget."""
        settings = {"batch_size": 2, "max_batch_tokens": 6, "bucket_by_length": True, **kwargs}
        return Predictor(IncrementModel(), Tokenizer(), GenerationConfig(max_new_tokens=4), **settings)

    def test_memory_outputs_restore_order_and_completion_boundaries(self):
        """Return ordered completions while file APIs and communication are unavailable."""
        inputs = [{"id": "long", "prompt": "1 2 3"}, "4", "1 2"]
        original = deepcopy(inputs)
        predictor = self.predictor()
        with patch("builtins.open", side_effect=AssertionError("unexpected file I/O")), \
                patch("pathlib.Path.open", side_effect=AssertionError("unexpected file I/O")), \
                patch("torch.distributed.all_gather_object", side_effect=AssertionError("unexpected collective")):
            rows = predictor.predict(inputs)
        self.assertEqual([row["id"] for row in rows], ["long", 1, 2])
        self.assertEqual([row["generated_text"] for row in rows], ["4 5", "5", "3 4 5"])
        self.assertEqual([row["prompt_tokens"] for row in rows], [3, 1, 2])
        self.assertEqual([row["generated_tokens"] for row in rows], [3, 2, 4])
        self.assertEqual([row["finish_reason"] for row in rows], ["eos", "eos", "eos"])
        self.assertEqual([row["ordinal"] for row in rows], [0, 1, 2])
        self.assertEqual(inputs, original)
        self.assertTrue(predictor.model.training)

    def test_single_prompt_and_dictionary_need_no_configuration(self):
        """Defaults permit direct string and dictionary input with list results."""
        predictor = Predictor(IncrementModel(), Tokenizer())
        self.assertEqual(predictor.predict("3")[0]["generated_text"], "4 5")
        result = predictor.predict({"id": "question", "prompt": "4"})
        self.assertEqual(result[0]["id"], "question")
        self.assertEqual(result[0]["generated_text"], "5")

    def test_special_tokens_follow_explicit_model_tokenizer_priority(self):
        """Per-call tokens override the model snapshot, which precedes tokenizer fallback."""
        model = IncrementModel()
        tokenizer = Tokenizer()
        tokenizer.eos_token_id, tokenizer.pad_token_id = 8, 9
        predictor = Predictor(model, tokenizer)
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            predictor.predict("3", eos_token_id=[4, 5])
        config = generated.call_args.kwargs["generation_config"]
        self.assertEqual(config.eos_token_id, [4, 5])
        self.assertEqual(config.pad_token_id, 6)
        self.assertEqual(model.generation_config.eos_token_id, 6)
        self.assertEqual(predictor.generation_config.eos_token_id, 6)
        model.generation_config = GenerationConfig()
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            Predictor(model, tokenizer).predict("3")
        config = generated.call_args.kwargs["generation_config"]
        self.assertEqual(config.eos_token_id, 8)
        self.assertEqual(config.pad_token_id, 9)
        self.assertIsNone(model.generation_config.eos_token_id)
        self.assertIsNone(model.generation_config.pad_token_id)

    def test_model_defaults_and_per_call_overrides_do_not_mutate_configs(self):
        """Sample settings come from the model; explicit configs and kwargs remain caller-owned."""
        model = IncrementModel()
        model.generation_config.max_new_tokens = 1
        model.generation_config.temperature = 0.7
        model.generation_config.top_k = 0
        original = model.generation_config.to_dict()
        predictor = Predictor(model, Tokenizer())
        self.assertEqual(predictor.predict("1")[0]["generated_tokens"], 1)
        self.assertEqual(predictor.predict("1", max_new_tokens=3)[0]["generated_tokens"], 3)
        self.assertEqual(predictor.predict("1")[0]["generated_tokens"], 1)
        self.assertEqual(model.generation_config.to_dict(), original)
        self.assertEqual(predictor.generation_config.to_dict(), original)
        config = GenerationConfig(max_new_tokens=2, eos_token_id=[4, 5], pad_token_id=0)
        explicit = Predictor(model, Tokenizer(), config)
        config.eos_token_id.append(7)
        self.assertEqual(explicit.generation_config.eos_token_id, [4, 5])
        overrides = {"eos_token_id": [6], "max_new_tokens": 4}
        before = deepcopy(overrides)
        self.assertEqual(explicit.predict("1", **overrides)[0]["generated_tokens"], 4)
        self.assertEqual(overrides, before)

    def test_model_config_fallback_and_explicit_none_eos(self):
        """Derive absent generation metadata from model config and allow disabling EOS per call."""
        model = IncrementModel()
        del model.generation_config
        model.config = PretrainedConfig.from_dict({"eos_token_id": 4, "pad_token_id": 0})
        predictor = Predictor(model, Tokenizer())
        self.assertEqual(predictor.predict("3")[0]["generated_tokens"], 1)
        rows = predictor.predict("3", eos_token_id=None, max_new_tokens=4)
        self.assertEqual(rows[0]["generated_tokens"], 4)
        self.assertEqual(rows[0]["finish_reason"], "length")
        self.assertEqual(predictor.generation_config.eos_token_id, 4)
        with self.assertRaisesRegex(ValueError, "transformers.GenerationConfig"):
            Predictor(model, Tokenizer(), {"max_new_tokens": 1})

    def test_missing_pad_uses_first_eos_and_unresolved_pad_fails(self):
        """Allow EOS-backed padding while rejecting inputs with no padding token source."""
        model = IncrementModel()
        model.generation_config = GenerationConfig(eos_token_id=[4, 5], pad_token_id=None)
        tokenizer = Tokenizer()
        tokenizer.eos_token_id = tokenizer.pad_token_id = None
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            Predictor(model, tokenizer).predict("3")
        self.assertEqual(generated.call_args.kwargs["generation_config"].pad_token_id, 4)
        self.assertIsNone(tokenizer.pad_token_id)
        model.generation_config.eos_token_id = None
        with self.assertRaisesRegex(ValueError, "pad_token_id is unresolved"):
            Predictor(model, tokenizer).predict("3")

    def test_invalid_special_tokens_from_metadata_fail_before_forward(self):
        """Metadata fallback must receive the same validation as explicit parameters."""
        for field, value in (("eos_token_id", []), ("eos_token_id", [2, True]), ("pad_token_id", -1),
                             ("pad_token_id", [2])):
            for source in ("model", "tokenizer"):
                with self.subTest(field=field, value=value, source=source):
                    model, tokenizer = IncrementModel(), Tokenizer()
                    if source == "model":
                        setattr(model.generation_config, field, value)
                    else:
                        setattr(model.generation_config, field, None)
                        setattr(tokenizer, field, value)
                    with self.assertRaises(ValueError):
                        Predictor(model, tokenizer).predict("3")
                    self.assertEqual(model.calls, 0)

    def test_batches_reuse_resolved_config_and_default_model_device(self):
        """Inputs use the model's device and later metadata changes do not affect a bound predictor."""
        model = IncrementModel()
        predictor = Predictor(model, Tokenizer(), batch_size=1)
        self.assertEqual(predictor.device, predictor.model.weight.device)
        predictor.model.generation_config.eos_token_id = 4
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            rows = predictor.predict(["3", "4"])
        self.assertEqual([row["generated_text"] for row in rows], ["4 5", "5"])
        self.assertEqual([row["generated_tokens"] for row in rows], [3, 2])
        self.assertEqual(generated.call_count, 2)
        first_config = generated.call_args_list[0].kwargs["generation_config"]
        for call in generated.call_args_list:
            self.assertIs(call.kwargs["generation_config"], first_config)
            self.assertEqual(call.kwargs["input_ids"].device, predictor.device)
        explicit = self.predictor(device="cpu")
        self.assertEqual(explicit.device, torch.device("cpu"))

    def test_supplied_rng_is_reproducible_and_advances_across_calls(self):
        """Predictor consumes caller RNG state without recreating or reseeding it."""
        options = GenerationConfig(max_new_tokens=4, do_sample=True, top_k=0)
        rng = torch.Generator().manual_seed(7)
        first = Predictor(UniformModel(), Tokenizer(), options, rng=rng)
        second = Predictor(UniformModel(), Tokenizer(), options, rng=torch.Generator().manual_seed(7))
        initial_state = rng.get_state().clone()
        self.assertEqual(first.predict("1"), second.predict("1"))
        following_state = rng.get_state().clone()
        self.assertFalse(torch.equal(initial_state, following_state))
        following_result = first.predict("1")
        self.assertEqual(following_result, second.predict("1"))
        self.assertFalse(torch.equal(following_state, rng.get_state()))
        rng.set_state(following_state)
        self.assertEqual(first.predict("1"), following_result)

    def test_max_length_counts_padded_batch_width(self):
        """HF total-length limits reserve the whole padded prompt width for each row."""
        predictor = Predictor(IncrementModel(), Tokenizer(), batch_size=2)
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            rows = predictor.predict(["1", "1 2 3", "2 3"], max_length=5, eos_token_id=None)
        self.assertEqual([row["generated_tokens"] for row in rows], [2, 2, 3])
        self.assertEqual([call.kwargs["generation_config"].max_new_tokens
                          for call in generated.call_args_list], [2, 3])
        self.assertEqual([row["finish_reason"] for row in rows], ["length", "length", "length"])

    def test_max_length_checks_every_batch_before_forward(self):
        """A later overlong prompt must fail before an earlier valid batch starts."""
        predictor = Predictor(IncrementModel(), Tokenizer(), batch_size=1)
        with patch("hyper_parallel.infer.predict.predictor.generate") as generated:
            with self.assertRaisesRegex(ValueError, "max_length"):
                predictor.predict(["1", "1 2 3"], max_length=3)
        generated.assert_not_called()

    def test_max_new_tokens_precedes_total_length_and_zero_skips_forward(self):
        """An explicit new-token budget overrides total length, including an empty completion."""
        predictor = Predictor(IncrementModel(), Tokenizer(), GenerationConfig(max_new_tokens=2))
        rows = predictor.predict("1 2 3", max_length=1, eos_token_id=None)
        self.assertEqual(rows[0]["generated_tokens"], 2)
        before = predictor.model.calls
        rows = predictor.predict("1 2 3", max_new_tokens=0)
        self.assertEqual(rows[0]["generated_tokens"], 0)
        self.assertEqual(rows[0]["generated_text"], "")
        self.assertEqual(predictor.model.calls, before)
        rows = predictor.predict("1", max_new_tokens=None, max_length=2)
        self.assertEqual(rows[0]["generated_tokens"], 1)

    def test_absent_lengths_keep_engine_default_without_changing_hf_config(self):
        """None length settings retain the existing 256-new-token engine fallback."""
        config = GenerationConfig(max_new_tokens=None, max_length=None)
        predictor = Predictor(IncrementModel(), Tokenizer(), config)
        with patch("hyper_parallel.infer.predict.predictor.generate", wraps=generate) as generated:
            predictor.predict("4")
        self.assertEqual(generated.call_args.kwargs["generation_config"].max_new_tokens, 256)
        self.assertIsNone(config.max_new_tokens)
        self.assertIsNone(predictor.generation_config.max_new_tokens)

    def test_empty_batch_returns_without_generation(self):
        """A rank with no assigned inputs needs neither a forward pass nor a collective."""
        with patch("hyper_parallel.infer.predict.predictor.generate") as mock_generate:
            self.assertEqual(self.predictor().predict([]), [])
        mock_generate.assert_not_called()

    def test_invalid_requests_fail_before_any_generation(self):
        """Validate the complete request list, including later records, up front."""
        values = [None, 1, "", ["1", " "], [{"id": "same", "prompt": "1"}, {"id": "same", "prompt": "2"}],
                  {"prompt": "1", "messages": []}, {"id": True, "prompt": "1"}, {},
                  {"messages": []}, {"messages": [{"role": "user", "content": [{"type": "image"}]}]}]
        with patch("hyper_parallel.infer.predict.predictor.generate") as mock_generate:
            for inputs in values:
                with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                    self.predictor().predict(inputs)
        mock_generate.assert_not_called()

    def test_messages_use_tokenizer_template_and_explicit_override(self):
        """Encode the complete history without mutating caller-owned messages."""
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "t"}]},
                    {"role": "tool", "content": "t", "tool_call_id": "t"}]
        original = deepcopy(messages)
        predictor = self.predictor()
        self.assertEqual(predictor.predict({"messages": messages})[0]["generated_text"], "4 5")
        self.assertEqual(messages, original)
        predictor.tokenizer.chat_template = None
        with self.assertRaisesRegex(ValueError, "chat_template"):
            predictor.predict({"messages": messages})
        predictor.chat_template = "explicit-template"
        self.assertEqual(predictor.predict({"messages": messages})[0]["prompt_tokens"], 2)

    def test_prompt_budget_is_checked_before_generation(self):
        """An oversized later request must not run the earlier valid batch first."""
        predictor = self.predictor(batch_size=1, max_batch_tokens=2, bucket_by_length=False)
        with patch("hyper_parallel.infer.predict.predictor.generate") as mock_generate:
            with self.assertRaisesRegex(ValueError, "max_batch_tokens"):
                predictor.predict(["1", "1 2 3"])
        mock_generate.assert_not_called()

    def test_failure_propagates_and_same_instance_can_be_reused(self):
        """No partial result escapes an exception, and a later call can retry."""
        predictor = self.predictor()
        expected = predictor.predict(["3", "4"])
        with patch("hyper_parallel.infer.predict.predictor.generate", side_effect=RuntimeError("model failed")):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                predictor.predict(["3", "4"])
        self.assertEqual(predictor.predict(["3", "4"]), expected)

    def test_batch_settings_are_validated(self):
        """Reject invalid public batching limits before executing a model."""
        for settings in ({"batch_size": 0}, {"batch_size": True}, {"max_batch_tokens": -1},
                         {"max_batch_tokens": True}, {"bucket_by_length": "yes"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.predictor(**settings)

    def test_token_budget_counts_padded_width(self):
        """Length buckets honor the padded rather than unpadded input budget."""
        requests = [EncodedRequest(PredictionRequest(i, i, prompt="x"), [1] * length)
                    for i, length in enumerate([1, 3, 2, 3])]
        batches = list(plan_batches(requests, batch_size=2, max_batch_tokens=6, bucket_by_length=True))
        self.assertEqual([len(batch) for batch in batches], [2, 2])
        self.assertTrue(all(max(len(item.token_ids) for item in batch) * len(batch) <= 6 for batch in batches))

    def test_reserved_template_arguments_are_rejected(self):
        """Callers cannot remove the generation prefix through template overrides."""
        requests = normalize_requests({"messages": [{"role": "user", "content": "u"}]})
        with self.assertRaisesRegex(ValueError, "rendering arguments"):
            encode_requests(requests, Tokenizer(), chat_template_kwargs={"add_generation_prompt": False})

    def test_predictor_does_not_import_task_host_or_evaluation(self):
        """The request-processing package remains independent of task hosts."""
        root = Path(predict_package.__file__).resolve().parent
        forbidden = ("hyper_parallel.trainer", "hyper_parallel.evaluation")
        sources = list(root.rglob("*.py"))
        self.assertTrue(sources, str(root))
        for path in sources:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith(forbidden), str(path))
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.startswith(forbidden) for alias in node.names), str(path))
