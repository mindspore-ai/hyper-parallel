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
"""Standalone CLI contracts without loading real weights or accelerator devices."""

import ast
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from examples.predict import run_predict


class TestPredictCLI(unittest.TestCase):
    """Verify argument validation, loader inputs, and in-memory JSON output."""

    def setUp(self) -> None:
        """Replace model loading and device setup while capturing CLI output."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.model_loader = stack.enter_context(patch.object(run_predict.HyperAutoModelForCausalLM, "from_pretrained"))
        self.tokenizer_loader = stack.enter_context(patch.object(run_predict.AutoTokenizer, "from_pretrained"))
        self.predictor_class = stack.enter_context(patch.object(run_predict, "Predictor"))
        self.backend = stack.enter_context(patch.object(run_predict, "get_device_type", return_value="cpu"))
        stack.enter_context(patch.dict(os.environ, {"WORLD_SIZE": "1"}))
        stack.enter_context(patch(
            "torch.distributed.init_process_group", side_effect=AssertionError("distributed init"),
        ))
        self.predictor = self.predictor_class.return_value
        self.predictor.predict.return_value = [{"id": 0, "generated_text": "你好"}]
        self.stdout = stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))

    def test_defaults_leave_hf_generation_config_unchanged_and_print_json(self):
        """Omitted generation flags must not become overrides of model metadata."""
        run_predict.main(["--model", "local-model", "--prompt", "你好"])

        self.model_loader.assert_called_once_with("local-model", torch_dtype="auto", attn_implementation="eager")
        self.tokenizer_loader.assert_called_once_with("local-model")
        self.predictor_class.assert_called_once_with(
            self.model_loader.return_value.eval.return_value, self.tokenizer_loader.return_value,
            device=torch.device("cpu"), rng=None, batch_size=1, max_batch_tokens=None,
            bucket_by_length=False, chat_template_kwargs={},
        )
        self.predictor.predict.assert_called_once_with(["你好"])
        self.assertEqual(json.loads(self.stdout.getvalue()), {"id": 0, "generated_text": "你好"})
        self.assertIn("你好", self.stdout.getvalue())

    def test_explicit_options_and_chat_requests_reach_predictor(self):
        """Pass batching, sampling, template settings, and seeded RNG without a YAML config."""
        messages = [{"role": "user", "content": "北京有哪些景点？"}]
        run_predict.main([
            "--model", "local-model", "--messages", json.dumps(messages),
            "--messages", json.dumps(messages), "--device", "cpu", "--dtype", "float32",
            "--batch-size", "2", "--max-batch-tokens", "64", "--bucket-by-length",
            "--max-new-tokens", "32", "--temperature", "0.7", "--top-k", "8", "--top-p", "0.9",
            "--repetition-penalty", "1.2", "--no-do-sample", "--no-use-cache",
            "--no-enable-thinking", "--seed", "42",
        ])

        self.model_loader.assert_called_once_with("local-model", torch_dtype=torch.float32, attn_implementation="eager")
        settings = self.predictor_class.call_args.kwargs
        self.assertEqual(settings["batch_size"], 2)
        self.assertEqual(settings["max_batch_tokens"], 64)
        self.assertTrue(settings["bucket_by_length"])
        self.assertEqual(settings["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(settings["rng"].initial_seed(), 42)
        self.assertEqual(settings["rng"].device, torch.device("cpu"))
        self.predictor.predict.assert_called_once_with(
            [{"messages": messages}, {"messages": messages}], max_new_tokens=32,
            temperature=0.7, top_k=8, top_p=0.9, repetition_penalty=1.2, do_sample=False, use_cache=False,
        )

    def test_repeated_prompts_print_one_json_record_per_result(self):
        """CLI batching returns every result through stdout in predictor order."""
        expected = [{"id": 0, "generated_text": "first"}, {"id": 1, "generated_text": "second"}]
        self.predictor.predict.return_value = expected
        run_predict.main(["--model", "local-model", "--prompt", "a", "--prompt", "b", "--do-sample"])

        self.predictor.predict.assert_called_once_with(["a", "b"], do_sample=True)
        self.assertEqual([json.loads(line) for line in self.stdout.getvalue().splitlines()], expected)

    def test_invalid_requests_and_limits_fail_before_loading(self):
        """Catch malformed user inputs before model/tokenizer downloads or weight allocation."""
        invalid = (
            [], ["--prompt", " "], ["--messages", "not-json"], ["--messages", "{}"],
            ["--messages", "[]"], ["--messages", '[{"role":"invalid","content":"x"}]'],
            ["--prompt", "x", "--messages", "[]"], ["--prompt", "x", "--batch-size", "0"],
            ["--prompt", "x", "--max-batch-tokens", "-1"], ["--prompt", "x", "--max-new-tokens", "-1"],
            ["--prompt", "x", "--temperature", "nan"], ["--prompt", "x", "--top-p", "1.1"],
            ["--prompt", "x", "--top-k", "-1"], ["--prompt", "x", "--seed", str(2 ** 64)],
        )
        for args in invalid:
            with self.subTest(args=args), self.assertRaises(SystemExit) as raised:
                run_predict.main(["--model", "local-model", *args])
            self.assertEqual(raised.exception.code, 2)
        self.model_loader.assert_not_called()
        self.tokenizer_loader.assert_not_called()

    def test_multiprocess_and_cross_backend_requests_fail_before_loading(self):
        """Never silently replicate workers or materialize weights on another backend."""
        args = ["--model", "local-model", "--prompt", "x"]
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}), self.assertRaises(SystemExit):
            run_predict.main(args)
        self.backend.return_value = "cuda"
        with self.assertRaisesRegex(ValueError, "detected cuda backend"):
            run_predict.main([*args, "--device", "cpu"])
        self.model_loader.assert_not_called()
        self.tokenizer_loader.assert_not_called()

    def test_accelerator_is_selected_before_loading_weights(self):
        """Select the requested device before the automatic model materialization path runs."""
        self.backend.return_value = "cuda"
        calls = []
        self.model_loader.side_effect = lambda *args, **kwargs: calls.append("load") or self.model_loader.return_value
        with patch.object(torch.cuda, "set_device", side_effect=lambda device: calls.append(str(device))):
            run_predict.main(["--model", "local-model", "--prompt", "x", "--device", "cuda:3"])

        self.assertEqual(calls, ["cuda:3", "load"])
        self.assertEqual(self.predictor_class.call_args.kwargs["device"], torch.device("cuda:3"))

    def test_example_has_no_trainer_or_yaml_imports(self):
        """Keep the public example independent of Trainer configuration and initialization."""
        tree = ast.parse(Path(run_predict.__file__).read_text(encoding="utf-8"))
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        self.assertFalse(any("trainer" in name or name == "yaml" for name in imports if name))
