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
"""Observe per-rank input, gradient and weight signatures during graph replay."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import hyper_parallel

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.trainer.callbacks import Callback
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.text_trainer import TextTrainer


def signature(value):
    """Return shape, dtype and a digest of the contiguous tensor bytes."""
    host = value.detach().cpu().contiguous()
    digest = hashlib.sha256(host.reshape(-1).view(torch.uint8).numpy()).hexdigest()
    return [list(host.shape), str(host.dtype), digest]


def read_reference(root, rank):
    """Load the Eager run on the same rank."""
    path = root / f"eager-rank{rank}.jsonl"
    return {entry["phase"]: entry for entry in map(json.loads, path.read_text().splitlines())}


class ParityCallback(Callback):
    """Save exact parameter/gradient signatures and compare equivalent graph shards."""

    def __init__(self, trainer, root, mode, rank):
        super().__init__(trainer)
        self.mode = mode
        self.rank = rank
        self.path = root / f"{mode}-rank{rank}.jsonl"
        self.reference = (
            read_reference(root, rank)
            if mode != "eager" and (root / f"eager-rank{rank}.jsonl").exists()
            else {}
        )

    def record(self, phase, payload):
        """Append a phase to this rank-specific observation file."""
        with self.path.open("a") as stream:
            stream.write(json.dumps({"phase": phase, **payload}) + "\n")

    def compare_state(self, phase, *, grads=False):
        """Compare local signatures with the matching Eager phase, if present."""
        expected = self.reference.get(phase, {}).get("tensors", {})
        compiler = self.trainer.graph_compiler
        padded = getattr(compiler.joint_graph.graph_module, "fsdp_padded_params", {}) if compiler else {}
        tensors = {}
        for name, parameter in self.trainer.model.named_parameters():
            value = parameter.grad if grads else parameter
            if value is None:
                continue
            if not grads and not parameter.requires_grad and isinstance(parameter, DTensor):
                value = parameter.full_tensor()
            if isinstance(value, DTensor):
                value = value.to_local()
            want = expected.get(name)
            if want and name in padded and list(value.shape) != want[0]:
                shape = want[0]
                if (
                    len(shape) == value.ndim
                    and list(value.shape[1:]) == shape[1:]
                    and value.shape[0] >= shape[0]
                ):
                    if torch.count_nonzero(value.detach()[shape[0] :]).item():
                        raise ValueError(f"Nonzero graph-only padding for {name} in {phase}")
                    value = value[: shape[0]]
            tensors[name] = signature(value)
        row = {"tensors": tensors}
        if self.reference:
            differences = sorted(
                name for name in expected.keys() | tensors.keys() if expected.get(name) != tensors.get(name)
            )
            row["different"] = differences
            row["shape_different"] = [
                name
                for name in differences
                if name not in expected or name not in tensors or expected[name][:2] != tensors[name][:2]
            ]
        self.record(phase, row)
        if self.reference and phase == "initial" and row["different"]:
            raise ValueError(f"Initial weights differ on rank {self.rank}: {row['different'][:12]}")

    def on_train_begin(self, state, **kwargs):
        """Record initial weights at the corresponding point in each mode."""
        if self.mode == "eager":
            self.compare_state("initial")
        else:
            self.trainer.graph_compiler.add_post_compile_hook(lambda: self.compare_state("initial"))

    def on_step_end(self, state, loss, loss_dict, grad_norm, **kwargs):
        """Record updated weights and optimizer-step metrics."""
        step = state.global_step
        self.compare_state(f"weight-{step}")
        self.record(f"metrics-{step}", {"loss": loss, "grad_norm": grad_norm})
        if self.rank == 0:
            print(f"RESULT step={step} loss={loss} norm={grad_norm}", flush=True)


def main():
    """Run the capture and collect per-rank comparisons."""
    config_file, run_dir, mode = sys.argv[1:]
    recipe = os.environ["DSV_RECIPE"]
    rank = int(os.environ["RANK"])
    print("CHECKOUT", hyper_parallel.__file__, torch.__version__, flush=True)
    if Path(hyper_parallel.__file__).resolve().parent.parent != Path(os.environ["CANDIDATE"]).resolve():
        raise RuntimeError("Incorrect HyperParallel checkout")
    app = TextTrainer(load_training_config(config_file))
    base = app.base
    print("MESH", rank, base.config.accelerator, base.config.fsdp_config, flush=True)
    callback = ParityCallback(base, Path(run_dir), mode, rank)
    base._callbacks.append(callback)
    get_batch = base.get_batch
    if base.graph_compiler is not None and os.environ["DSV_TRACE_MARKS"] == "1":
        adapter = get_batch.runtime_input_adapter
        original_prepare = adapter.prepare_graph_inputs

        def observe(data):
            result = original_prepare(data)
            pack = result["packed_seq_params"]
            print("INPUT KEYS", list(result.keys()), flush=True)
            print(f"SLOTS {rank} { {k:t.shape for k,t in pack.graph_block_starts.items()} }", flush=True)
            print(
                "MARKS",
                rank,
                [
                    str((tuple(t.shape), getattr(t, "_dynamo_dynamic_indices", None)))
                    for t in torch.utils._pytree.tree_leaves(result)
                    if torch.is_tensor(t)
                ],
                flush=True,
            )
            return result

        adapter.prepare_graph_inputs = observe
    clip_grad = base.clip_grad_norm

    class ObserveBatch:
        """Capture each rank's original inputs, including natural document boundaries."""

        def __init__(self):
            self.runtime_input_adapter = get_batch.runtime_input_adapter

        def __call__(self, iterator):
            inputs, targets = get_batch(iterator)
            step = base.state.global_step + 1
            if "mixed" in recipe:
                n = (512, 384, 448)[step - 1]
                storage = {}

                def trim(t):
                    if not torch.is_tensor(t) or t.ndim != 2 or t.shape[1] != 512:
                        return t
                    if id(t) not in storage:
                        storage[id(t)] = t[:, :n].clone(memory_format=torch.contiguous_format)
                    return storage[id(t)]

                inputs = {k: trim(t) for k, t in inputs.items()}
                targets = {k: trim(t) for k, t in targets.items()}
                print("shared labels", inputs["labels"] is targets["labels"], flush=True)
                ends = inputs["packed_seq_params"].cu_seq_lens
                ends = torch.cat((ends[ends < n], ends.new_tensor([n])))
                inputs["packed_seq_params"] = SharedCompressedPackedSequence(ends, 0, n, n)
            if "vary" in recipe:
                n = (128, 96, 112)[(step - 1) % 3]

                def crop(x):
                    if isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape[1] == 128:
                        return (
                            x[:, :n].clone(memory_format=torch.contiguous_format)
                            if "dense" in recipe
                            else x[:, :n].clone()
                        )
                    return x

                inputs = {k: crop(t) for k, t in inputs.items()}
                targets = {k: crop(t) for k, t in targets.items()}
                if mode == "marked":
                    torch._dynamo.mark_dynamic(inputs["input_ids"], 1)
                    torch._dynamo.mark_dynamic(targets["labels"], 1)
                ends = torch.tensor([0, n], dtype=torch.int32)
                inputs["packed_seq_params"] = SharedCompressedPackedSequence(ends, 0, n, n)
            pack = inputs["packed_seq_params"]
            ends = pack.cu_seq_lens
            if "inject" in recipe or "align" in recipe:
                n = pack.global_sequence_length
                ptr = [[], [n // 2 - 1], [n // 4 - 1, n // 2, n // 2 + 1]][(step - 1) % 3]
                if "align" in recipe:
                    ptr = [[], [n // 2 - 2], [n // 4 - 2, n // 2, n // 2 + 2]][(step - 1) % 3]
                ends = torch.tensor([0, *ptr, n], dtype=ends.dtype, device=ends.device)
                inputs["packed_seq_params"] = SharedCompressedPackedSequence(
                    ends, pack.local_query_start, pack.local_query_length, n
                )
            if base.graph_compiler is not None:
                print("configured dims", base.graph_compiler.dynamic_arg_dims, flush=True)
            print(f"step={step} bounds={ends.tolist()} rank={rank}", flush=True)
            callback.record(
                f"batch-{step}",
                {
                    "input_ids": signature(inputs["input_ids"]),
                    "position_ids": signature(inputs["position_ids"])
                    if inputs.get("position_ids") is not None
                    else None,
                    "bounds": signature(ends),
                    "odd_boundaries": int((ends.remainder(2) != 0).sum().item()),
                    "targets": {
                        name: signature(value)
                        for name, value in targets.items()
                        if isinstance(value, torch.Tensor)
                    },
                },
            )
            return inputs, targets

    def before_clip(*, gradient_divisor=1.0):
        callback.compare_state(f"grad-{base.state.global_step + 1}", grads=True)
        norm = clip_grad(gradient_divisor=gradient_divisor)
        callback.compare_state(f"postclip-{base.state.global_step + 1}", grads=True)
        return norm

    base.get_batch = ObserveBatch()
    base.clip_grad_norm = before_clip
    if base.graph_compiler:
        base.graph_compiler.add_post_compile_hook(lambda: print("CAPTURE_DONE", flush=True))
    app.train()


if __name__ == "__main__":
    main()
