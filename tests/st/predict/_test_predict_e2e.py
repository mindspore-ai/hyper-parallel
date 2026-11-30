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
"""Real Qwen3/Qwen3-MoE generation and independent DP acceptance workers."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GenerationConfig as HFGenerationConfig
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from examples.predict.run_predict import main as predict_main
from hyper_parallel.infer import GenerationConfig, generate
from hyper_parallel.infer.predict import Predictor


def _device():
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(rank)
        return torch.device(f"npu:{rank}"), "hccl"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        return torch.device(f"cuda:{rank}"), "nccl"
    return torch.device("cpu"), "gloo"


def _model(device, moe=False):
    """Build a deterministic tiny Qwen3 or Qwen3-MoE model for generation parity."""
    torch.manual_seed(7)
    kwargs = {"vocab_size": 32, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
              "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 128,
              "eos_token_id": None, "pad_token_id": 0, "tie_word_embeddings": False,
              "attn_implementation": "eager"}
    if moe:
        config = Qwen3MoeConfig.from_dict({**kwargs, "num_experts": 4, "num_experts_per_tok": 2,
                                          "moe_intermediate_size": 16})
        model = Qwen3MoeForCausalLM(config)
    else:
        model = Qwen3ForCausalLM(Qwen3Config.from_dict(kwargs))
    return model.to(device).eval()


def _tokenizer():
    vocabulary = {"<pad>": 0, "<unk>": 1, **{f"w{i}": i for i in range(2, 32)}}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>")


def test_greedy_matches_huggingface() -> None:
    """Compare actual model tokens with HF for cache/no-cache and left padding."""
    device, _ = _device()
    torch.set_num_threads(1)
    ids = torch.tensor([[0, 0, 4, 5], [2, 3, 4, 7]], device=device)
    mask = ids.ne(0).long()
    for moe in (False, True):
        model = _model(device, moe)
        for use_cache in (False, True):
            expected = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=5,
                                      do_sample=False, use_cache=use_cache, pad_token_id=0)
            actual = generate(model, ids, attention_mask=mask, return_dict=True,
                              generation_config=GenerationConfig(max_new_tokens=5, use_cache=use_cache,
                                                                 eos_token_id=None, pad_token_id=0))
            for row, prompt_length in enumerate(actual.prompt_lengths.tolist()):
                torch.testing.assert_close(actual.sequences[row, prompt_length:prompt_length + 5],
                                           expected[row, ids.size(1):])
            assert actual.generated_lengths.tolist() == [5, 5]
            assert actual.finish_reasons == ["length", "length"]
            assert all(parameter.grad is None for parameter in model.parameters())


def test_prediction_uses_hf_generation_config() -> None:
    """Honor inherited HF total lengths and per-call overrides on padded real-model batches."""
    device, _ = _device()
    torch.set_num_threads(1)
    tokenizer = _tokenizer()
    tokenizer.padding_side = "left"
    prompts = ["w4 w5", "w2 w3 w4 w7"]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    for moe in (False, True):
        model = _model(device, moe)
        model.generation_config = HFGenerationConfig(max_length=7, do_sample=False, pad_token_id=0)
        predictor = Predictor(model, tokenizer, device=device, batch_size=2)
        for overrides, count in (({}, 3), ({"max_new_tokens": 2}, 2)):
            expected = model.generate(**inputs, **overrides)
            records = predictor.predict(prompts, **overrides)
            for index, record in enumerate(records):
                completion = expected[index, inputs.input_ids.size(1):]
                assert record["generated_text"] == tokenizer.decode(completion, skip_special_tokens=True)
                assert record["generated_tokens"] == count
                assert record["finish_reason"] == "length"
            assert model.generation_config.max_length == 7
            assert model.generation_config.max_new_tokens is None
            assert predictor.generation_config.max_new_tokens is None


def _assert_hf_completions(
        records: list[dict], prompts: list[str], model: Any, tokenizer: Any, device: torch.device,
        max_new_tokens: int = 4,
) -> None:
    """Compare in-memory completions, token counts, and order with HF."""
    assert len(records) == len(prompts)
    assert [record["ordinal"] for record in records] == list(range(len(prompts)))
    for record, prompt in zip(records, prompts):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        expected = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=0)
        completion = expected[0, inputs.input_ids.size(1):]
        assert record["generated_text"] == tokenizer.decode(completion, skip_special_tokens=True)
        assert record["prompt_tokens"] == inputs.input_ids.size(1)
        assert record["generated_tokens"] == completion.numel()
        assert record["finish_reason"] == "length"


def test_dp_prediction_returns_local_results() -> None:
    """Callers distribute requests; empty lanes and local failures need no coordination."""
    device, backend = _device()
    torch.set_num_threads(1)
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    model, tokenizer = _model(device), _tokenizer()
    predictor = Predictor(model, tokenizer, HFGenerationConfig(max_new_tokens=4, do_sample=False, pad_token_id=0),
                          device=device, batch_size=2,
                          max_batch_tokens=10, bucket_by_length=True)
    try:
        for count in (5, 1):
            prompts = [" ".join(f"w{index + 2}" for index in range(length)) for length in range(1, count + 1)]
            requests = [{"id": index, "prompt": prompt} for index, prompt in enumerate(prompts)][rank::world]
            records = predictor.predict(requests)
            _assert_hf_completions(records, prompts[rank::world], model, tokenizer, device)
            assert [record["id"] for record in records] == list(range(rank, count, world))
            # This test owns collection; Predictor performs no rank synchronization.
            collected = [None] * world
            dist.all_gather_object(collected, records)
            assert sorted(record["id"] for lane in collected for record in lane) == list(range(count))

        saved_forward = model.forward
        if rank == 1:
            model.forward = _failed_forward
        try:
            records = predictor.predict("w2 w3")
            outcome = "success"
            assert len(records) == 1
        except RuntimeError as error:
            outcome = str(error)
        finally:
            model.forward = saved_forward
        outcomes = [None] * world
        dist.all_gather_object(outcomes, outcome)
        assert outcomes[0] == "success"
        assert "injected model failure" in outcomes[1]
        _assert_hf_completions(predictor.predict("w2 w3"), ["w2 w3"], model, tokenizer, device)
    finally:
        dist.destroy_process_group()


def _failed_forward(**kwargs):
    del kwargs
    raise RuntimeError("injected model failure")


def test_cli_loads_hf_model_without_trainer() -> None:
    """Load local HF assets through the standalone CLI and inherit generation settings."""
    device, _ = _device()
    torch.set_num_threads(1)
    assert not dist.is_initialized()
    model, tokenizer = _model(torch.device("cpu")), _tokenizer()
    model.generation_config = HFGenerationConfig(max_new_tokens=3, do_sample=False, pad_token_id=0)
    prompts = ["w2 w3", "w4", "w5 w6 w7"]
    with tempfile.TemporaryDirectory(prefix="hp-predict-cli-") as directory:
        root = Path(directory)
        model.save_pretrained(root)
        tokenizer.save_pretrained(root)
        before = set(root.rglob("*"))
        argv = ["--model", directory, "--device", str(device), "--dtype", "float32",
                "--attn-implementation", "eager", "--batch-size", "2", "--bucket-by-length"]
        for prompt in prompts:
            argv.extend(["--prompt", prompt])
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            predict_main(argv)
        records = [json.loads(line) for line in stdout.getvalue().splitlines() if line.startswith('{"id":')]
        _assert_hf_completions(records, prompts, model.to(device), tokenizer, device, max_new_tokens=3)
        assert [record["id"] for record in records] == list(range(len(prompts)))
        assert set(root.rglob("*")) == before, "Prediction must not create output artifacts"
        assert not dist.is_initialized(), "Standalone prediction must not initialize a process group"
