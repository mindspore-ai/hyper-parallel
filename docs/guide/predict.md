# Text prediction

**English** | [简体中文](predict.zh.md)

See the [Predict design](../design/predict_design.md) for complete loading examples,
module responsibilities, and the measured validation scope.

`Predictor` accepts text in memory and returns generated text in memory. The caller supplies an already
loaded model and tokenizer. The standalone [CLI example](../../examples/predict/run_predict.py) prepares
these objects and prints the returned results. Neither entry uses Trainer or a training configuration.

Validation covers native Qwen3 and Qwen3-MoE small-model architectures and official Qwen3-0.6B weights,
with the complete model held on one device.
Applications may run independent processes, each with a full model replica and its own inputs. Model-parallel
and parameter-sharded generation, quantization and replacement-operator combinations require separate
integration and validation; training support alone does not establish generation support.

## Python API

First load the model and tokenizer. This example uses local Qwen3-0.6B weights and one NPU.
Select the device before loading: the existing loader materializes weights on the current device.

```python
import torch
import torch_npu
from transformers import AutoTokenizer

from hyper_parallel.models import HyperAutoModelForCausalLM

model_dir = "/path/to/Qwen3-0.6B"
torch.npu.set_device(0)
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = HyperAutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    local_files_only=True,
).eval()
```

Create a Predictor and reuse the loaded model across calls:

```python
from hyper_parallel.infer.predict import Predictor

predictor = Predictor(
    model,
    tokenizer,
    batch_size=2,
    bucket_by_length=True,
    chat_template_kwargs={"enable_thinking": False},
)
results = predictor.predict([
    {"id": "plain", "prompt": "Introduce Beijing."},
    {"id": "chat", "messages": [{"role": "user", "content": "What is the capital of China?"}]},
], max_new_tokens=128, do_sample=False)
print(results[0]["generated_text"])
```

The constructor is:

```text
Predictor(model, tokenizer, generation_config=None, *, device=None, rng=None, batch_size=1,
          max_batch_tokens=None, bucket_by_length=False, chat_template=None,
          chat_template_kwargs=None)
```

`predict(inputs, **generation_kwargs)` accepts one prompt string, one request dictionary, or a list of strings and dictionaries.
A dictionary contains exactly one of `prompt` or `messages`, and may contain a unique string or integer `id`.
Missing IDs use zero-based positions within this call. Duplicate IDs, blank prompts and malformed messages
raise an error before generation. `predict([])` returns `[]`.

Messages contain the complete conversation history; prediction generates the next assistant reply.
They use the tokenizer's built-in chat template unless `chat_template` supplies an explicit Jinja template.
A tokenizer without a template requires that override. `chat_template_kwargs` passes template settings such
as Qwen3's `enable_thinking`. Plain prompts are tokenized directly, without applying a chat template.

The model must already be materialized on its execution device. By default, `Predictor` allocates input
tensors on the model's parameter device. Pass `device` to choose the input device, or `rng` to supply a
`torch.Generator` for sampling. Specifying a device does not move the model. The generator is a Python object,
whose state advances across sampling calls. `Predictor` does not create or move the model, configure
parallelism or restore a training checkpoint.

## Standalone prediction from a training recipe

Load the YAML with `load_training_config`. The `build_predictor` factory builds the model, tokenizer and
batch runtime in the prediction process, using the model target's
base weight loader. To restore a complete DCP model, specify a checkpoint directory or `LATEST`. The
latter searches `checkpoint.checkpoint_dir` and raises if no checkpoint exists. The factory constructs
no training dataset or optimizer.

```python
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor

config = load_training_config("train.yaml", ["--checkpoint.restore_from=/path/to/checkpoint"])
predictor = build_predictor(config, batch_size=2)
results = predictor.predict(["Describe Beijing", "Describe Shanghai"], max_new_tokens=32)
```

The default builds a complete single-device model with compatible operator and storage settings.
For multiple devices, initialize the process group first, then call `build_predictor(config, parallel=True)`.
All ranks in a replica submit the same requests and generation settings.
Recipe prediction requires `use_cache=False` and rebuilds the full prefix at each step. Only equal-length
requests share a batch. Online text treats each request as one document and indexed text retains its EOD
policy. The configured batch runtime supplies attention masks, position IDs and model-specific fields.

## Results and multiple processes

Each call returns one dictionary per input, in that call's original input order:

```json
{"id":"plain","ordinal":0,"generated_text":"Beijing is the capital of China.","prompt_tokens":4,"generated_tokens":8,"finish_reason":"eos"}
```

Token counts above are illustrative. `ordinal` is the zero-based position in this call, even when an explicit
ID is supplied. `generated_tokens` includes a terminating EOS and excludes padding; text decoding removes
special tokens. `finish_reason` is `eos` or `length`. The shared engine result also has `stop` for its existing
custom stopping criteria; Predictor does not expose custom stopping criteria.

Each Python process handles only the inputs passed to it. `Predictor` does not split requests across DP ranks,
gather results or synchronize failures. The application owns request distribution, result collection and any
persistence. Each request produces one result; multiple candidates (`n > 1`) and interrupted-run resume are
not provided. Changing batch composition, execution order or process assignment can change sampled answers;
there is no request-specific RNG guarantee.

## Command-line use

Run the [standalone example](../../examples/predict/run_predict.py) from the repository root with an HF
model directory or model ID. The example loads weights with `HyperAutoModelForCausalLM.from_pretrained`,
loads the tokenizer, constructs `Predictor` and prints one JSON result per line:

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --batch-size 2 --max-new-tokens 128 --no-do-sample \
  --prompt 'Introduce Beijing.' --prompt 'Translate into Chinese: Good morning.'
```

For chat input, use `--messages` and the tokenizer's chat template:

```bash
python examples/predict/run_predict.py \
  --model /path/to/Qwen3-0.6B --device npu:0 --dtype bfloat16 \
  --max-new-tokens 128 --no-do-sample --no-enable-thinking \
  --messages '[{"role":"user","content":"What is the capital of China?"}]'
```

Each `--prompt` adds one text request; each `--messages` adds one conversation encoded as a JSON array.
Both flags can be repeated, but cannot be mixed in one invocation. Prompts are tokenized directly;
messages use the chat template. `--no-enable-thinking` is a Qwen3 template option, not a general model setting.

The script runs on one device in one process, without `torchrun`, a process group or automatic DP request
assignment. `--device` must match the detected backend: `npu:N` for NPU, `cuda:N` for CUDA, or `cpu`
on a CPU-only host; omitting it uses the current device. `--dtype` defaults to `auto`, following the HF
model configuration, and attention defaults to `eager`.

Generation flags only override fields explicitly supplied; otherwise the loaded model's HF generation
configuration applies. For example, `--no-do-sample` selects greedy generation. `--seed` optionally seeds
the process's sampling RNG. `--batch-size`, `--max-batch-tokens` and `--bucket-by-length` control static batching.
Run `python examples/predict/run_predict.py --help` for the complete argument list.

The example needs no training YAML or dataset and has no DCP/`LATEST` restore entry. Each result's `id` and
`ordinal` are its zero-based input position, and output retains input order. The caller chooses whether to
capture stdout or save results; prediction creates no result files.

## Batching, length buckets and KV cache

[`batch_size`](../../hyper_parallel/infer/predict/batching.py) caps requests per batch in this process.
With `bucket_by_length=True`, the predictor sorts this call's encoded prompts from shortest to longest before
forming batches. Inputs are rectangular `[request_count, longest_prompt_in_batch]` tensors: shorter prompts
receive left padding, and `attention_mask` marks valid positions. Returned results retain input order.

For four requests with prompt lengths `100, 900, 120, 880`, a two-request batch cap and sufficient token budget:

| Batch policy | Two batches | Total padding |
| --- | --- | --- |
| Input order | `(100, 900)`, `(120, 880)` | 1560 tokens |
| Sorted by length | `(100, 120)`, `(880, 900)` | 40 tokens |

`max_batch_tokens` bounds `request_count × longest_prompt_in_batch`, including prompt padding but excluding
newly generated tokens. A batch may contain fewer than `batch_size` requests. A single oversized request fails
without silent truncation. `max_new_tokens` separately limits newly generated tokens per request.
This prompt budget does not replace the model's context-length or KV-cache memory limits.

Batching is static: the whole batch completes before the next starts. Requests that finish early remain in
the batch and are not replaced by new requests. Continuous batching is not implemented. Whether padding is
needed also depends on the execution backend's support for variable-length sequences.

The original generation path can reuse Key/Value states within one call with `use_cache=True`.
Separate predict calls do not share a KV cache. For multi-turn conversation, maintain a `messages` list,
append a user message, call `predictor.predict({"messages": messages})`, then append the returned
`generated_text` as an assistant message. The loaded model can be reused, but each turn prefills the complete
history. The caller owns the interaction loop and context-length management.

## Generation configuration

Predict uses Hugging Face's `transformers.GenerationConfig`. Without an explicit configuration, the
constructor copies `model.generation_config`; if absent, it derives one from `model.config`, or uses HF defaults.
`model.config` primarily describes the model architecture; `generation_config` contains generation settings.
A model's sampling settings such as `do_sample`, `temperature`, `top_k` and `top_p` are inherited as well as
its special token IDs. Calls can override individual fields without changing the model or predictor defaults:

```python
results = predictor.predict("Introduce Beijing.", max_new_tokens=128, do_sample=False)
```

An explicit HF configuration replaces the model's generation configuration as the base:

```python
from transformers import GenerationConfig

config = GenerationConfig.from_pretrained(model_dir)
predictor = Predictor(model, tokenizer, generation_config=config)
results = predictor.predict("Introduce Beijing.", max_new_tokens=128)
```

The caller loads this configuration before constructing Predictor. HyperParallel's HF model loader also
loads `generation_config.json` for its deferred weight-loading path, so model-provided settings survive
construction through `from_config`. Predictor itself reads no model or configuration files.

Each call copies its base configuration, applies explicit overrides, validates supported options and converts
them to the existing HyperParallel engine configuration. The standalone CLI passes only explicit generation
flags as these overrides. No extra public options or runtime class is needed.

Supported generation controls are `max_new_tokens`, `max_length`, `do_sample`, `temperature`, `top_k`,
`top_p`, `repetition_penalty`, `use_cache`, `eos_token_id` and `pad_token_id`.
Enabled unsupported features such as beam search or multiple returned sequences raise an error before
model execution. Accepting HF configuration does not mean implementing every HF generation feature or
running the HF generation algorithm.

`max_new_tokens` takes precedence over `max_length`. When only `max_length` is set, the new-token budget
is `max_length - longest_prompt_in_batch`, including left padding in the input width. All batches must have
room to generate; an invalid later batch is rejected before the first forward call. Both lengths truly unset
fall back to 256 new tokens; inherited HF length values still take effect. Prefer `max_new_tokens` for a
budget that does not change with prompt length or batching.

Missing special token IDs can be filled from the tokenizer; a missing PAD can fall back to the first EOS ID.
Multiple EOS IDs are supported. Passing `eos_token_id=None` explicitly to `predict` disables EOS stopping
without filling it from the tokenizer. An unresolved PAD requires an explicit value before generation.

## Module boundaries and tensor inputs

The text interface lives in `hyper_parallel/infer/predict/` and calls the lower-level `infer.generate` engine.
Import `Predictor` from `hyper_parallel.infer.predict`; it is not re-exported by `hyper_parallel.infer`.
Neither layer imports Trainer, and Trainer does not dispatch prediction. The Python caller or standalone
CLI loads the model and tokenizer through the existing model interfaces. `Predictor` validates and batches
requests, invokes `infer.generate`, decodes completions and returns dictionaries. The tensor interface below
remains available when the caller already owns tokenization and padding.

For already tokenized tensors, pass HyperParallel's existing `GenerationConfig` through the tensor entry:

```python
from hyper_parallel.infer import GenerationConfig, generate

config = GenerationConfig(max_new_tokens=128, eos_token_id=tokenizer.eos_token_id,
                          pad_token_id=tokenizer.pad_token_id)
result = generate(model, input_ids, generation_config=config, attention_mask=mask, return_dict=True)
```

Direct `infer.generate` calls use `GenerationConfig` without resolving model or tokenizer metadata.
Its historical defaults remain EOS `2` and PAD `0`; set IDs appropriate to the model.
`GenerationConfig(eos_token_id=None)` disables EOS stopping. This engine configuration remains separate
from `transformers.GenerationConfig`; existing positional and keyword `generation_config` calls are supported.

The default return value is a Tensor. `return_dict=True` returns `GenerationResult` with `sequences`,
`prompt_lengths`, `generated_lengths` and `finish_reasons`. Explicit lengths let Predict extract each completion
correctly even when padding uses the EOS token. The generation loop records them as requests finish.
This change does not add MindFormers-style convenience keyword arguments to `model.generate`.
A native Hugging Face model's `model.generate(...)` uses the Hugging Face generation loop; it is a separate entry
from HyperParallel's `infer.generate`.

## Validation entry points

```bash
python -m pytest -q tests/ut/infer tests/ut/predict
python -m pytest -q tests/torch/predict/test_predict_e2e.py
```

System tests use real two-layer randomly initialized FP32 models and synthetic data. They do not establish
coverage for full-size models, BF16, quantization or replacement-operator combinations. System tests require
the matching device/backend; CPU tests cannot replace NPU acceptance.
The official Qwen3-0.6B BF16 NPU run and regression counts are recorded separately in the
[design's validation results](../design/predict_design.md#9-validation-and-results).
