# HyperParallel text prediction design

**English** | [简体中文](./predict_design.zh.md)

This document describes how to use Predict, its module responsibilities, implementation boundaries, and
validation results. Predict accepts text or a complete conversation history, calls HyperParallel's existing
generation engine, and returns the generated text together with information identifying each request.

The implementation and design are delivered in [Predict PR #1691](https://github.com/mindspore-ai/hyper-parallel/pull/1691).
Usage instructions are available in the [English guide](../guide/predict.md) and [Chinese guide](../guide/predict.zh.md).
Loss/PPL evaluation is a separate feature; see the
[Eval design](https://github.com/wang-hua-2019/hyper-parallel/blob/feat/standalone-eval-p0/docs/design/eval_design.md)
and [PR #1692](https://github.com/mindspore-ai/hyper-parallel/pull/1692).

## 1. Use cases and scope

Predict generates a response from inputs supplied to a model. It supports these use cases:

- Call an already loaded model from a Python application for question answering, translation, summarization,
  or text generation for a downstream task.
- Process multiple requests, group them by input length to reduce padding, and retrieve results in input order.
- Load an adapted model's Hugging Face configuration (`config.json`) and weights, then generate text through
  the Python API or CLI.
- Maintain conversation history in an application and call the same Predictor repeatedly for multi-turn dialogue.

The caller supplies inputs and receives results directly in memory. Predict requires no training dataset,
training YAML, or Trainer. It creates no prediction result files and provides no manifest or resume protocol.
The caller decides how to read inputs and save results. The CLI loads a model and prints results; it is a small
example, not a separate prediction framework.

### 1.1 Three entry points

| Entry point | Input | Return value or output | Who prepares the model |
| --- | --- | --- | --- |
| `Predictor.predict()` | A string, request dictionary, or list of requests | `list[dict]` in input order | Python caller |
| `examples/predict/run_predict.py` | CLI `--prompt` or `--messages` | One JSON line per result | The example uses the existing HF model-loading interface |
| `infer.generate()` | Tokenized, left-padded two-dimensional token tensors | Tensor by default, optionally `GenerationResult` | Caller |

The CLI calls `Predictor`, so both use the same generation path. Call `infer.generate()` directly when token
tensors are already available; there is no need to convert them back to text and pass them through Predictor.

### 1.2 Current support boundaries

| Capability | Current boundary |
| --- | --- |
| Models | Native Qwen3 and Qwen3-MoE architectures have been validated; the official-weight run uses Qwen3-0.6B |
| Devices | The complete model resides on one device; validation covers CPU and Ascend NPU |
| Multiple processes | An application may launch independent processes, each holding a complete model, and distribute requests and collect results itself |
| Generation | Greedy decoding, temperature sampling, top-k, top-p, repetition penalty, EOS stopping, and length stopping |
| Batching | Static batches, optionally sorted by length; one response per request |
| Conversations | Complete `messages` histories, rendered with the tokenizer's chat template |
| Cache | KV cache may be used within one generation call; it is not retained between Predict calls |

This implementation does not integrate Predict with TP/CP/EP/PP/SP or FSDP/HSDP-sharded models. Quantization,
replacement operators, and arbitrary model-family combinations have not been validated. The underlying `infer`
engine has some parallel extension parameters; their presence does not establish support through this text API.
The caller must supply a model within these boundaries. Predict does not detect and reject every possible
external model wrapper.

Beam search, multiple candidates per request, token streaming, continuous batching, automatic DP request
assignment, cross-process failure synchronization, and online serving are outside this scope. Enabling an
unsupported feature in the HF generation configuration raises an explicit error.

## 2. Architecture and responsibilities

Solid arrows below represent calls and data flow. Load the model once, then reuse Predictor across calls.

```mermaid
flowchart TD
    App["Python application"] --> Load["Existing model interface loads HF configuration and weights<br/>AutoTokenizer loads the tokenizer"]
    CLI["examples/predict/run_predict.py<br/>Parse arguments and select one device"] --> Load
    Load --> Predict
    App -->|"prompt / messages and per-call options"| Predict
    CLI -->|"prompt / messages and explicit options"| Predict
    subgraph InferModule["hyper_parallel/infer/"]
        subgraph PredictModule["predict/: text interface"]
            Predict["Predictor<br/>Hold model and tokenizer; copy HF generation configuration"]
            Requests["Validate requests → encode → form static batches → left-pad"]
            Decode["Extract new tokens and decode text<br/>Restore input order"]
            Predict --> Requests
        end
        Infer["generation.py: underlying infer.generate<br/>prefill → token-by-token decode<br/>Sampling, stopping, optional KV cache"]
        Requests --> Infer
        Infer -->|"Sequences, lengths, and finish reasons"| Decode
    end
    Decode --> Results["list[dict]"]
    Results -->|"Return to caller"| App
    Results -->|"CLI prints"| Stdout["One JSON line per result"]
```

| File | Responsibility |
| --- | --- |
| [`infer/predict/types.py`](../../hyper_parallel/infer/predict/types.py) | Define internal requests; normalize strings, prompts, and messages; validate IDs and input formats |
| [`infer/predict/batching.py`](../../hyper_parallel/infer/predict/batching.py) | Tokenization, chat templates, static batching, left padding, and attention masks |
| [`infer/predict/generation.py`](../../hyper_parallel/infer/predict/generation.py) | Copy the HF configuration, merge per-call overrides, validate, and convert to the existing infer configuration |
| [`infer/predict/predictor.py`](../../hyper_parallel/infer/predict/predictor.py) | Connect the steps, call the generation engine, decode, and return results |
| [`infer/generation.py`](../../hyper_parallel/infer/generation.py) | The single HyperParallel autoregressive generation loop |
| [`examples/predict/run_predict.py`](../../examples/predict/run_predict.py) | Single-process CLI that loads the HF model and tokenizer, then calls Predictor |

The text interface lives in `hyper_parallel/infer/predict/`, within the same `infer/` package as the generation
engine. Calls flow from `caller → infer.predict.Predictor → infer.generate`; the caller uses `models` to load
the model. Import the text interface with `from hyper_parallel.infer.predict import Predictor`.
`infer/__init__.py` does not re-export Predictor, so importing only the underlying generation interface does
not load the text interface's HF dependencies.
`infer/predict/` does not import Trainer, and Trainer does not dispatch prediction. There is no
`TextTrainer.predict()`, `run_mode=predict`, prediction YAML, or separate training-checkpoint restoration component.

## 3. Python API and complete example

### 3.1 Load HF model configuration and weights

The following example runs in an NPU environment with compatible PyTorch, torch_npu, Transformers, and
HyperParallel installations. `/path/to/Qwen3-0.6B` must contain `config.json`, the model weights, and tokenizer
files. When `generation_config.json` exists, the model-loading interface also reads its generation settings.

```python
import torch
import torch_npu
from transformers import AutoTokenizer

from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.infer.predict import Predictor

model_dir = "/path/to/Qwen3-0.6B"
torch.npu.set_device(0)

tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = HyperAutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    local_files_only=True,
).eval()

predictor = Predictor(
    model,
    tokenizer,
    batch_size=2,
    bucket_by_length=True,
    chat_template_kwargs={"enable_thinking": False},
)

results = predictor.predict(
    {"messages": [{"role": "user", "content": "中国的首都是哪里？"}]},
    max_new_tokens=128,
    do_sample=False,
)
print(results[0]["generated_text"])
```

By default, `from_pretrained()` loads weights and materializes the model on the current device of the current
backend, so select the NPU first. `Predictor(device=...)` selects where input tensors are created; it does not
move the model. `enable_thinking` is a Qwen3 template option. Other models require options their templates support.

The public signatures are:

```text
Predictor(model, tokenizer, generation_config=None, *, device=None, rng=None,
          batch_size=1, max_batch_tokens=None, bucket_by_length=False,
          chat_template=None, chat_template_kwargs=None)

predict(inputs, **generation_kwargs) -> list[dict]
```

### 3.2 Text, batches, and conversation inputs

These examples reuse the `predictor` above:

```python
# Plain text is tokenized directly, without applying a chat template.
result = predictor.predict("北京是", max_new_tokens=32, do_sample=False)

# A top-level list contains independent requests and may mix strings and dictionaries.
results = predictor.predict(
    [
        {"id": "beijing", "messages": [{"role": "user", "content": "介绍一下北京。"}]},
        {"id": "translate", "messages": [{"role": "user", "content": "把 Good morning 翻译成中文。"}]},
        {"id": "complete", "prompt": "北京是"},
    ],
    max_new_tokens=128,
    do_sample=False,
)
for result in results:
    print(result["id"], result["generated_text"])
```

Each request must contain exactly one of `prompt` or `messages`. Its optional `id` must be a nonempty string
or an integer, unique within the call; omitted IDs use the zero-based input position. `ordinal` always records
that position so results can be reordered after length bucketing. Blank prompts, invalid messages, and duplicate
IDs fail before generation. `predict([])` returns `[]`.

Wrap conversation history in `{"messages": [...]}`; do not pass the message list directly as the top-level input.
The interface currently accepts text messages. Accepting assistant history with `tool_calls` does not mean that
it executes tool calls. Messages are encoded with `apply_chat_template(..., add_generation_prompt=True)`.
If the tokenizer has no template, supply `chat_template` explicitly. Pass additional template-supported settings
through `chat_template_kwargs`.

### 3.3 Multi-turn conversations

Predictor does not store conversation history. The application appends the previous response to `messages`
and submits the complete history for the next turn:

```python
messages = [{"role": "user", "content": "北京有哪些适合孩子的景点？"}]
answer = predictor.predict(
    {"messages": messages}, max_new_tokens=128, do_sample=False,
)[0]["generated_text"]
print(answer)

messages.append({"role": "assistant", "content": answer})
messages.append({"role": "user", "content": "其中哪个适合雨天去？"})
answer = predictor.predict(
    {"messages": messages}, max_new_tokens=128, do_sample=False,
)[0]["generated_text"]
print(answer)
```

Both turns reuse the loaded model, but each turn prefills the complete history again. The application owns
the interaction loop, history truncation, and context-length management. This interface does not return or
reuse a KV cache across calls.

### 3.4 Return value

`predict()` waits for all inputs in the call to finish and returns a result list at once; it does not stream tokens.
Each result contains these fields:

| Field | Meaning |
| --- | --- |
| `id` | Request ID; defaults to the original input position |
| `ordinal` | Zero-based input position within this call |
| `generated_text` | Only the newly generated response, decoded with special tokens skipped |
| `prompt_tokens` | Number of valid input tokens, excluding left padding |
| `generated_tokens` | Actual generated token count, including a terminating EOS and excluding PAD added after completion |
| `finish_reason` | `eos` when EOS is reached; `length` when the generation limit is reached |

The underlying `GenerationResult` also retains `stop` for existing custom stopping criteria in infer.
Predict does not expose that extension. For example, `max_new_tokens=0` returns an empty response, zero
generated tokens, and a finish reason of `length`.

## 4. Standalone CLI

Run directly with `python` from the repository root; no `torchrun` or training YAML is required:

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --batch-size 2 --bucket-by-length --max-new-tokens 128 \
  --no-do-sample --no-enable-thinking \
  --messages '[{"role":"user","content":"中国的首都是哪里？"}]' \
  --messages '[{"role":"user","content":"把 Good morning 翻译成中文。"}]'
```

For plain text, use `--prompt`, which can also be repeated:

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --max-new-tokens 32 --no-do-sample \
  --prompt '北京是' --prompt '上海是'
```

| Argument | Behavior |
| --- | --- |
| `--model` | Required HF model directory or model ID |
| `--prompt` / `--messages` | Choose exactly one; each can be repeated |
| `--device` | Defaults to the current device; must match the automatically detected backend |
| `--dtype` | `auto`, `float32`, `float16`, or `bfloat16`; defaults to `auto` |
| `--attn-implementation` | Defaults to `eager` |
| `--batch-size` / `--max-batch-tokens` / `--bucket-by-length` | Static batching settings |
| `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty` | Only explicitly supplied options override the model's generation configuration |
| `--do-sample` / `--no-do-sample` | Explicitly choose sampling or greedy decoding; inherit model settings when omitted |
| `--use-cache` / `--no-use-cache` | Explicitly control cache use; inherit model settings when omitted |
| `--enable-thinking` / `--no-enable-thinking` | Pass the corresponding Boolean value to the chat template |
| `--seed` | Seed this process's sampling RNG |

Select `npu:N` in an NPU environment, `cuda:N` in a CUDA environment, or `cpu` in a CPU-only environment.
Because the existing model loader materializes parameters on the current backend, the CLI rejects requests
for a different backend before allocating weights on the wrong device. The CLI supports one process and raises
an error when `WORLD_SIZE != 1`. Input formats and clearly invalid arguments are checked before loading weights.

Output fields match the Python API. Both `id` and `ordinal` are zero-based input positions; each result is
printed as one JSON line. The CLI creates no result files and exposes no training DCP/`LATEST` restoration entry.
Model loading reuses the project's existing HF weight reader; this does not add a training-checkpoint restoration
feature to the public prediction interface.

## 5. How generation configuration is resolved

### 5.1 Base configuration and per-call overrides

Predict accepts `transformers.GenerationConfig`. At construction, it selects and copies the base configuration
in this order:

```text
Explicit generation_config
  → otherwise copy model.generation_config
  → otherwise derive from a valid model.config
  → otherwise use HF's default GenerationConfig()
```

`model.config` describes the model architecture; `model.generation_config` holds generation settings such as
length, sampling, and special tokens. An explicit configuration replaces the model's generation configuration as the base;
it does not merely merge its non-default fields into the model's generation settings.

Each `predict(..., **generation_kwargs)` copies this base again, applies explicitly supplied per-call fields,
validates them, and converts the result to the existing `hyper_parallel.infer.GenerationConfig`. Overrides do
not change the model's or Predictor's defaults. The standalone CLI also passes only explicitly supplied
generation arguments, so argparse defaults cannot overwrite official model settings.

```python
from transformers import GenerationConfig

defaults = GenerationConfig.from_pretrained(model_dir, local_files_only=True)
predictor = Predictor(model, tokenizer, generation_config=defaults)
results = predictor.predict("北京是", max_new_tokens=32, do_sample=False)
```

Supported fields are `max_new_tokens`, `max_length`, `do_sample`, `temperature`, `top_k`, `top_p`,
`repetition_penalty`, `use_cache`, `eos_token_id`, and `pad_token_id`.
HF configurations contain more parameters. Unknown fields or enabled unsupported features raise an error
before the forward pass rather than being silently ignored.

### 5.2 Length and special tokens

- `max_new_tokens` limits newly generated tokens and takes precedence over `max_length`.
- With only `max_length`, each batch's new-token budget is `max_length - longest_prompt_length_in_batch`;
  the input width includes padding. Every batch must have room for generation, and lengths are checked
  before the first batch's forward pass.
- When neither limit is set, generation falls back to at most 256 new tokens. Inherited HF length settings
  still apply.
- Missing EOS/PAD settings are filled from the tokenizer. If PAD is still missing, the first EOS ID is tried;
  if PAD remains unresolved, an error is raised. EOS may be one ID or multiple IDs.
- Passing `eos_token_id=None` explicitly in the current call disables EOS stopping without refilling it
  from the tokenizer.

Use `max_new_tokens` when the generation budget should be independent of prompt lengths and batch composition.

## 6. Batching, randomness, and cache

### 6.1 Static batching

`encode_requests()` first produces token lists, `plan_batches()` chooses groups, and `pad_batch()` applies
padding. Request contents are not concatenated; each request occupies its own row in the batch.

`batch_size` limits the number of requests. `max_batch_tokens` limits
`request_count × longest_prompt_length_in_batch`. This budget includes input padding but excludes newly
generated tokens; it does not replace context-length or KV-cache memory limits. A single request exceeding
the budget raises an error and is not automatically truncated.

`bucket_by_length=True` sorts this call's inputs from shortest to longest before batching. For example,
with lengths `100, 900, 120, 880`, a limit of two requests per batch, and sufficient token budget:

| Policy | Two batches | Total padding |
| --- | --- | --- |
| Input order | `(100, 900)`, `(120, 880)` | 1560 tokens |
| Sorted by length | `(100, 120)`, `(880, 900)` | 40 tokens |

The model receives rectangular `[batch, sequence]` tensors. Shorter inputs receive left PAD; mask values are
0 for padding and 1 for valid input. The engine uses logits from the last position to predict the next token,
so every row must end with a valid input token. Results are reordered by `ordinal`; sorting does not change
which output corresponds to each input.

A batch must finish before the next one starts. Completed rows remain in the current batch, and new requests
are not inserted during execution. This distinguishes static batching from continuous batching. Variable-length
execution requires additional backend support and is not provided here.

### 6.2 RNG scope

`rng` is a `torch.Generator` controlling sampling randomness. Its device should match the sampling tensors:

```python
rng = torch.Generator(device="npu:0").manual_seed(42)
predictor = Predictor(model, tokenizer, rng=rng, batch_size=2)
results = predictor.predict(["北京是", "上海是"], max_new_tokens=32, do_sample=True)
```

The same generator's state advances across batches and calls. Recreating it with the same seed can reproduce
the random sequence under the same execution conditions. There is no independently derived RNG per request;
changing batching, order, or process assignment may change responses. `rng=None` uses PyTorch's default
generator. Greedy decoding does not consume sampling randomness.

### 6.3 KV-cache scope

Each generation call prefills the complete prompt, then decodes one token at a time. With `use_cache=True`
and a valid cache returned by the model, decoding reuses preceding Key/Value states. With cache disabled,
the complete current sequence is recomputed. Predict exposes no cache session across calls and does not
manage a cache lifecycle for multi-turn conversations.

## 7. Underlying token interface

Call `infer.generate()` directly when inputs are already tokenized. This example reuses the model and tokenizer
from Section 3:

```python
from hyper_parallel.infer import GenerationConfig as EngineGenerationConfig, generate

token_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "中国的首都是哪里？"}],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
)
input_ids = torch.tensor([token_ids], dtype=torch.long, device="npu:0")
config = EngineGenerationConfig(
    max_new_tokens=128,
    do_sample=False,
    eos_token_id=model.generation_config.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    use_cache=True,
)
result = generate(
    model,
    input_ids,
    generation_config=config,
    attention_mask=torch.ones_like(input_ids),
    return_dict=True,
)
start = result.prompt_lengths[0].item()
count = result.generated_lengths[0].item()
completion = result.sequences[0, start:start + count].cpu().tolist()
print(tokenizer.decode(completion, skip_special_tokens=True))
```

The signature is `generate(model, input_ids, generation_config=None, attention_mask=None, *, return_dict=False)`.
Padded batches require a binary mask of the same shape with contiguous left padding and at least one valid
token per row. This entry uses HyperParallel's existing engine configuration and does not automatically read
HF model or tokenizer generation metadata. Historical defaults remain EOS `2` and PAD `0`; explicitly set
values appropriate to the model.

The default return value is a Tensor. `return_dict=True` returns `GenerationResult`:

| Field | Meaning |
| --- | --- |
| `sequences` | Prompt and generated tokens after removing input left padding; rows are padded on the right to a common final width |
| `prompt_lengths` | Valid input length for each request |
| `generated_lengths` | Actual generated length for each request, including a terminating EOS and excluding padding |
| `finish_reasons` | Per-request `eos`, `length`, or `stop` from underlying custom stopping criteria |

New content occupies `[prompt_length:prompt_length + generated_length]`. PAD and EOS may be identical;
scanning for PAD cannot reliably determine the generated length. This change adds no MindFormers-style
`model.generate()` wrapper. Native HF models' `model.generate()` still runs the HF generation loop,
which is a separate entry from `hyper_parallel.infer.generate()`.

## 8. Why existing infer and model-loading code changes are needed

Predictor reuses the generation loop and weight loader. Changes add only behavior required for the text
interface to work correctly:

| Change | Reason and boundary |
| --- | --- |
| Optional `GenerationResult` from infer | Record each request's generated length and finish reason; preserve the default Tensor return value |
| Left-padding validation and length handling | Extract valid prompts and responses correctly when batch lengths differ; reject right padding and empty rows |
| Pass `rng` into sampling | Use caller-controlled random state; `None` retains the default RNG |
| Exclude padding history from repetition penalties | Padding is not user input and must not penalize a token merely because it filled the batch, especially when PAD=EOS |
| Read HF `generation_config.json` in the deferred-loading path | Preserve official sampling and stopping settings when the model is constructed through `from_config` and weights are loaded later |
| Preserve existing parameter aliases across `to_empty()` | Keep shared embedding and output-head weights tied during meta materialization, including checkpoints that store only one copy |

If the HF generation configuration file is absent, retain the configuration created with the model. An existing
file that is corrupt or cannot be parsed does not trigger a silent fallback. Predictor itself reads configuration
only from memory and performs no file or network access.

The parameter-alias fix restores only attributes that referred to the same `Parameter` object before
materialization. It does not call `tie_weights()` again to force together parameters that parallel wrapping has
separated, nor does it copy the entire weight set. Existing nonpersistent-buffer preservation remains intact.
Tests cover loading a real small Qwen3 checkpoint with only one embedding copy and ensure distinct parameters
are not incorrectly retied.

## 9. Validation and results

The following local acceptance runs completed on 2026-12-02 after rebasing the standalone Predictor/CLI
implementation onto master `bad20b589691`. The tested commit was `5481dc447690`; counts come from that
rebased implementation:

| Validation | Result | Coverage |
| --- | --- | --- |
| CPU unit tests and regression | 405 passed, 339 subtests; 43.72 seconds | Requests, batching, HF configuration, generation, loading, and related Trainer regressions |
| CPU E2E and infer compatibility | 46 passed; 43.03 seconds | Real small models and existing generation-interface behavior |
| NPU E2E | 4 passed; two NPUs, 105.40 seconds | Qwen3/Qwen3-MoE greedy parity with HF, cache on/off, configuration inheritance, independent processes, and CLI loading |
| Official Qwen3-0.6B NPU CLI | All 3 requests completed; one NPU, 24.93 seconds | BF16, eager, single-process `python` entry, and responses matching the previous validation |
| Static checks | Passed | pylint, code style, diff formatting, and documentation links |

The three outputs from the official weights were “中国的首都是北京。”, “Today's weather is very good.”,
and “现在一共有5个苹果。” Generated token counts were 6, 8, and 8 respectively, all ending at EOS.
The CLI run created no new files in its working directory. Public validation records are available in
[Predict PR #1691](https://github.com/mindspore-ai/hyper-parallel/pull/1691).
CPU unit/regression, CPU E2E, and NPU E2E logs reported 6, 5, and 5 warnings respectively.

System tests use two-layer FP32 models and synthetic data to verify generation semantics and interface
consistency. The official Qwen3-0.6B BF16 run separately verifies real-weight loading and responses.
These results do not cover full-size Qwen3-MoE weights, quantization, or arbitrary parallel combinations.
In multiprocess tests, the test caller distributes requests, initializes process groups, and collects results;
Predictor and the CLI do not perform these tasks automatically.

Main validation entry points:

```bash
python -m pytest -q tests/ut/infer tests/ut/predict
python -m pytest -q tests/ut/auto_models/_transformers
python -m pytest -q tests/torch/predict/test_predict_e2e.py
```

The last command includes system tests requiring real devices and matching backends. Passing CPU tests
does not replace NPU acceptance.

### 9.1 Additional validation after moving the package

After moving the text interface to `hyper_parallel/infer/predict/` on 2026-12-02, the following additional
local checks passed. They validate the package relocation and are recorded separately from the functional
acceptance above; overlapping test counts must not be added together.
The tested Python code corresponds to commit `2f9714ac`. Verified versions for these checks were
Python 3.11.6, Torch 2.9.1, and Transformers 5.16.1; the NPU runs used torch_npu 2.9.1.

| Validation | Result |
| --- | --- |
| CPU regression | 47 passed, 81 subtests |
| NPU E2E | 4 passed; two NPUs, 91.88 seconds |
| Separate wheel installation | 43 passed, 81 subtests: 7 CLI tests and 36 Predictor/generation tests |

Commands used for these checks:

```bash
# CPU regression
python -m pytest -q tests/ut/predict tests/ut/infer tests/torch/predict/test_predict_e2e.py -p no:cacheprovider

# NPU E2E
python -m pytest -q tests/torch/predict/test_predict_e2e.py -p no:cacheprovider

# Installed wheel: run copies of these tests outside the source checkout.
python -m pytest -v tests/ut/predict/test_cli.py -p no:cacheprovider
python -m pytest -v tests/ut/predict/test_predictor.py tests/ut/infer/test_generation.py -p no:cacheprovider
```

The wheel contains 5 Python files in the new package; the old `hyper_parallel.predict` package is absent.
Imports and architecture checks used the package's actual installed location in a separate environment,
confirming that the scan covered the new package's source. See the public validation records in
[Predict PR #1691](https://github.com/mindspore-ai/hyper-parallel/pull/1691).
These local results do not establish that PR CI has passed.

## 10. Change log

- 2026-12-02: Move the text interface under `infer/predict`, add bilingual design documentation, and replace
  machine-specific evidence locations with public PR references.
