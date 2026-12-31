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
"""Exercise eager vocab-parallel CE under low-precision Ascend autocast."""

import math
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from hyper_parallel import init_device_mesh
from hyper_parallel.components.losses._vocab_parallel_cross_entropy import vocab_parallel_cross_entropy_local


def test_vocab_parallel_autocast_long_sequence() -> None:
    """Feature: TP=2 eager vocab-parallel mean cross entropy under NPU autocast.
    Description: Process 65,536 valid target-zero labels in FP16 and BF16.
    Expectation: Loss and all local gradients match the analytical dense reference.
    """
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        mesh = init_device_mesh("npu", (2,), mesh_dim_names=("tp",))
        count, vocab_size = 65536, 8
        target = torch.zeros(count, device="npu", dtype=torch.long)
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.zeros((count, vocab_size // 2), device="npu", dtype=dtype, requires_grad=True)
            with torch.autocast("npu", dtype=dtype):
                loss = vocab_parallel_cross_entropy_local(
                    logits, target, vocab_size=vocab_size, mesh=mesh, reduction="mean",
                )
            loss.backward()
            # All eight equal logits give softmax=1/8. Only rank 0 owns target class 0.
            expected_loss = torch.tensor(math.log(vocab_size), device="npu", dtype=torch.float32)
            expected_grad = torch.full_like(logits, 1.0 / (vocab_size * count), dtype=torch.float32)
            if dist.get_rank() == 0:
                expected_grad[:, 0] -= 1.0 / count
            torch.testing.assert_close(loss.float().reshape(()), expected_loss, rtol=1e-6, atol=1e-6)
            # A loose gradient tolerance would let zero gradients on rank 1 pass.
            torch.testing.assert_close(logits.grad.float(), expected_grad, rtol=0, atol=1e-7)
    finally:
        dist.destroy_process_group()
