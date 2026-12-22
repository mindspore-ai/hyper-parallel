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
"""Replay the CPU attention experiments in a dedicated process."""
import json
import sys
import traceback
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

# Keep accelerator plugins out of this dedicated CPU process.
sys.modules["torch_npu"] = None
import torch
import yaml

from hyper_parallel.compile import GraphCompiler, PassConfig
from tests.ut.components.modules.test_document_layout import (
    _attention,
    _attention_loss,
    DeepseekV41Runtime,
    IndexedBoundaryResolver,
    OnlineBoundaryResolver,
    SharedCompressedPackedSequence,
)

torch.set_num_threads(1)


def delta(xs, ys):
    """Return the maximum absolute error, treating missing gradients as zero."""
    d = 0.0
    for a, b in zip(xs, ys):
        if a is None and b is None:
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        err = (a.detach() - b.detach()).abs().max().item()
        if not torch.isfinite(torch.tensor(err)):
            raise ValueError(f"Non-finite difference {err}")
        d = max(d, err)
    return d


def run(tag, ratio, k, mode, online, bounds, kl=0.001, probe=False):
    """Compare Eager and a single compiled graph on the specified document boundaries."""
    torch.manual_seed(0)
    e = _attention(ratio, k, kl)
    g = deepcopy(e)
    opts = [torch.optim.SGD(m.parameters(), lr=0.01, foreach=False, fused=False) for m in (e, g)]
    resolver = OnlineBoundaryResolver() if online else IndexedBoundaryResolver(1)
    b = SimpleNamespace(boundary_resolver=resolver, parallel_context=SimpleNamespace(cp_world_size=1))
    a = DeepseekV41Runtime(compress_ratios=[ratio])
    dyn = mode not in ("static", "explicit")
    dims = None if mode in ("static", "all") else {}
    if mode == "explicit":
        dims = {"model_inputs.packed_seq_params.graph_block_starts." + str(ratio): [0]}
    if mode == "ids":
        dims = {"model_inputs.input_ids": [1]}
    gc = GraphCompiler(
        g, _attention_loss, pass_config=PassConfig(fsdp_enabled=False), dynamic=dyn, dynamic_arg_dims=dims
    )
    if not probe or tag == "baseline":
        gc.dynamic_arg_dims = a.configure_graph_inputs(
            gc.dynamic_arg_dims, dynamic=dyn, model=g, batch_runtime=b
        )
    elif tag != "no_geometry":
        # Simulate adapter-only policy, independent of the compiler's mapping.
        a._graph_document_block_ratios = tuple(
            sorted(set(a.compress_ratios) & a._indexed_graph_block_ratios(g, b))
        )
        if a._graph_document_block_ratios != (ratio,):
            raise ValueError("Unexpected document block ratios")
    if probe:
        print(
            json.dumps(
                dict(
                    setup=tag,
                    ratios=a._graph_document_block_ratios,
                    dynamic=gc.dynamic,
                    dims=gc.dynamic_arg_dims,
                )
            ),
            flush=True,
        )
    gen = torch.Generator().manual_seed(42)
    first = None
    for i, ends in enumerate(bounds):
        n = ends[-1]
        data = {
            "input_ids": torch.randn(1, n, 16, generator=gen) * 0.3,
            "packed_seq_params": SharedCompressedPackedSequence(torch.tensor(ends), 0, n, n),
        }
        loss = _attention_loss(e, model_inputs=deepcopy(data))
        loss.backward()
        row = dict(case=tag, mode=mode, step=i + 1, length=n, docs=len(ends) - 1)
        try:
            prepared = a.prepare_graph_inputs(data)
            if probe:
                pack = prepared["packed_seq_params"]
                if tag not in ("baseline", "no_geometry", "no_mark"):
                    for t in pack.graph_block_starts.values():
                        torch._dynamo.mark_dynamic(t, 0)
                row["slots"] = {k: t.numel() for k, t in pack.graph_block_starts.items()}
                row["marked"] = [
                    j
                    for j, t in enumerate(torch.utils._pytree.tree_leaves(prepared))
                    if getattr(t, "_dynamo_dynamic_indices", None)
                ]
            out, _ = gc.forward_backward(model_inputs=prepared)
            if first is None:
                first = gc.joint_graph
                if probe:
                    row["symbolic"] = (
                        [str(t.shape) for t in first.input_guards.fake_tensors] if first.input_guards else []
                    )
            if gc.joint_graph is not first:
                raise RuntimeError("A new graph was captured during replay")
            row.update(
                loss=abs(loss.item() - out.item()),
                grad=delta([p.grad for p in e.parameters()], [p.grad for p in g.parameters()]),
            )
            row["grad_presence_diff"] = sum(
                (p.grad is None) != (r.grad is None) for p, r in zip(e.parameters(), g.parameters())
            )
            norms = [torch.nn.utils.clip_grad_norm_(m.parameters(), 0.025, foreach=False) for m in (e, g)]
            for opt in opts:
                opt.step()
                opt.zero_grad()
            row.update(
                norm=abs(norms[0].item() - norms[1].item()), weight=delta(e.parameters(), g.parameters())
            )
            print(json.dumps(row), flush=True)
        except Exception as ex:
            print(json.dumps({**row, "error": str(ex)[:300]}), flush=True)
            traceback.print_exc()
            raise SystemExit(1) from ex


if __name__ == "__main__":
    run(**yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")))
