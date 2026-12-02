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
"""Load one HF model and print in-memory predictions on a single device."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Sequence

import torch
from transformers import AutoTokenizer

from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.build_options import get_device_type
from hyper_parallel.infer.predict import Predictor
from hyper_parallel.infer.predict.types import normalize_requests


_GENERATION_OPTIONS = (
    "max_new_tokens", "temperature", "top_k", "top_p", "repetition_penalty", "do_sample", "use_cache",
)


def _nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return result


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def _positive_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def _parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str | dict]]:
    """Parse CLI options and validate requests before loading model assets."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="HF model directory or model identifier")
    requests = parser.add_mutually_exclusive_group(required=True)
    requests.add_argument("--prompt", action="append", help="Raw prompt text; repeat for a batch")
    requests.add_argument("--messages", action="append", help="JSON chat-message array; repeat for a batch")
    parser.add_argument("--device", help="Current backend device, such as npu:0 or cuda:0; cpu on CPU-only hosts")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--batch-size", type=_positive_int, default=1)
    parser.add_argument("--max-batch-tokens", type=_positive_int)
    parser.add_argument("--bucket-by-length", action="store_true")
    parser.add_argument("--max-new-tokens", type=_nonnegative_int)
    parser.add_argument("--temperature", type=_positive_float)
    parser.add_argument("--top-k", type=_nonnegative_int)
    parser.add_argument("--top-p", type=_positive_float)
    parser.add_argument("--repetition-penalty", type=_positive_float)
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int, help="Seed for this invocation's sampling RNG")
    args = parser.parse_args(argv)
    try:
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("this example runs in one process; invoke it with python, without torchrun")
        if not args.model.strip():
            raise ValueError("--model must not be empty")
        if args.top_p is not None and args.top_p > 1:
            raise ValueError("--top-p must be in (0, 1]")
        if args.seed is not None and not -(2 ** 63) <= args.seed < 2 ** 64:
            raise ValueError("--seed must be in [-2**63, 2**64)")
        inputs = args.prompt if args.prompt is not None else [
            {"messages": json.loads(value)} for value in args.messages
        ]
        normalize_requests(inputs)
    except ValueError as exc:
        parser.error(str(exc))
    return args, inputs


def _select_device(value: str | None) -> torch.device:
    """Select the current device on the backend used by the model loader."""
    backend = get_device_type()
    device = torch.device(value or backend)
    # The model loader materializes on the detected backend's current device.
    # Reject cross-backend requests rather than allocate on an unintended device.
    if device.type != backend or (backend == "cpu" and device.index is not None):
        raise ValueError(f"--device must use the detected {backend} backend (without an index for CPU)")
    if backend != "cpu":
        accelerator = getattr(torch, backend)
        if device.index is None:
            device = torch.device(backend, accelerator.current_device())
        accelerator.set_device(device)
    return device


def main(argv: Sequence[str] | None = None) -> None:
    """Load HF weights, generate caller-provided requests, and print one JSON record per result.

    Args:
        argv: Command-line arguments, defaulting to the process arguments.

    Note:
        Unspecified generation options inherit the model's HF generation config.
        This example does not initialize distributed execution or write result files.
    """
    args, inputs = _parse_args(argv)
    device = _select_device(args.device)
    rng = torch.Generator(device=device).manual_seed(args.seed) if args.seed is not None else None
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = HyperAutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=args.dtype if args.dtype == "auto" else getattr(torch, args.dtype),
        attn_implementation=args.attn_implementation,
    ).eval()
    predictor = Predictor(
        model, tokenizer, device=device, rng=rng, batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens, bucket_by_length=args.bucket_by_length,
        chat_template_kwargs={} if args.enable_thinking is None else {"enable_thinking": args.enable_thinking},
    )
    overrides = {name: getattr(args, name) for name in _GENERATION_OPTIONS if getattr(args, name) is not None}
    for result in predictor.predict(inputs, **overrides):
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
