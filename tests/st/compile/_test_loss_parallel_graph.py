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
"""Exercise the causal LM adapter and its TP reductions during joint graph replay."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from hyper_parallel import init_device_mesh
from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph, trace_model_graph
from hyper_parallel.core.tensor_parallel import loss_parallel
from hyper_parallel.models._transformers.loss_parallel import causal_lm_loss_parallel


def test_loss_parallel_joint_graph() -> None:
    """Feature: Joint training graph with vocabulary-sharded causal LM loss.
    Description: Replay different label ownership patterns across two HCCL ranks.
    Expectation: All TP reductions are captured and loss and gradients exactly match eager.
    """
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        mesh = init_device_mesh("npu", (2,), mesh_dim_names=("tp",))
        generator = torch.Generator().manual_seed(42)
        features = torch.randn(1, 6, 16, generator=generator).to("npu")
        weight = torch.randn(32, 16, generator=generator)
        model = torch.nn.Linear(16, 16, bias=False, device="npu")
        with torch.no_grad():
            model.weight.copy_(weight.chunk(2)[dist.get_rank()])

        def objective(module: torch.nn.Module, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            """Use aligned targets as supplied by the trainer."""
            with loss_parallel(mesh=mesh):
                return causal_lm_loss_parallel(module(features), labels, vocab_size=32, shift_labels=labels).squeeze(0)

        batches = (
            torch.tensor([[0, 16, -100, 15, 31, 1]], device="npu"),
            torch.tensor([[18, 17, 26, 29, -100, 25]], device="npu"),
            torch.tensor([[4, 2, 1, 3, 3, 0]], device="npu"),
        )
        joint = trace_model_graph(model, objective, {"features": features, "labels": batches[0]}, dynamic=True)
        reductions = [node.args[1] for node in joint.graph_module.graph.nodes
                      if str(node.target) == "_c10d_functional.all_reduce.default"]
        assert reductions == ["max", "sum", "sum"], f"Unexpected TP reductions: {reductions}"
        for labels in batches:
            inputs = {"features": features, "labels": labels}
            expected = objective(model, **inputs)
            grad, = torch.autograd.grad(expected, model.weight)
            loss, grads, _ = run_traced_graph(joint, model, inputs)
            torch.testing.assert_close(loss, expected, atol=0, rtol=0)
            torch.testing.assert_close(grads[0], grad, atol=0, rtol=0)
    finally:
        dist.destroy_process_group()
