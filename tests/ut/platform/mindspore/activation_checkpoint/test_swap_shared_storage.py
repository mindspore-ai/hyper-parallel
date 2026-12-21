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
"""Exercise mixed shared/private saved activations on real MindSpore CPU storage."""

import contextlib
import importlib
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")
os.environ["HYPER_PARALLEL_PLATFORM"] = "mindspore"

from tests.ut.platform.mindspore._ensure_mindspore_platform import ensure_mindspore_platform_default

ensure_mindspore_platform_default()

from hyper_parallel.core.activation_checkpoint.activation_checkpoint import CheckpointPolicy
from hyper_parallel.core.activation_checkpoint.swap import SwapManager
from hyper_parallel.platform.mindspore.activation_checkpoint.activation_swap import AsyncSaveOnCpu
from hyper_parallel.platform.mindspore.autograd_compat import enable_mindspore_backward_compat


@pytest.fixture
def cpu_transfer(monkeypatch: pytest.MonkeyPatch) -> SwapManager:
    """Only model the stream boundaries and pinned allocator. Copy actual tensor bytes."""
    enable_mindspore_backward_compat()
    module = importlib.import_module("hyper_parallel.core.activation_checkpoint.swap")
    monkeypatch.setattr(module, "_CPU_PINNED_POOL", type(module._CPU_PINNED_POOL)(list))
    monkeypatch.setattr(SwapManager, "_instance", None)
    platform = module.platform
    monkeypatch.setattr(platform, "new_event", MagicMock)
    monkeypatch.setattr(platform, "get_current_stream", lambda: 0)
    monkeypatch.setattr(platform, "get_stream_context", lambda: lambda _: contextlib.nullcontext())
    monkeypatch.setattr(platform, "empty_like", lambda t, **kw: ms.ops.zeros(t.shape, t.dtype))
    monkeypatch.setattr(platform, "cat", lambda ts, dim: ms.ops.concat(ts, dim))
    monkeypatch.setattr(platform, "alloc_tensor_buffer", lambda n, dtype, device, **kw: ms.ops.zeros((n,), dtype))
    manager = SwapManager()
    manager.set_current_group_name("mixed")
    return manager


@pytest.mark.parametrize("packed", [False, True])
def test_shared_activation_gradients(cpu_transfer, packed: bool) -> None:
    """Repeated x stays resident while y and z go through the actual storage swap path."""
    manager = cpu_transfer
    for seed in range(4):
        rng = np.random.default_rng(seed)
        a, b, c = [rng.standard_normal((32, 32)).astype(np.float32) for _ in range(3)]
        x, y, z = [ms.Tensor(v.copy()) for v in (a, b, c)]
        for tensor in (x, y, z):
            tensor.requires_grad_(True)
        hooks = AsyncSaveOnCpu(group_swap=packed)
        with patch.object(ms.Tensor, "device", property(lambda _: "Ascend:0")), hooks:
            loss = (x * y + x * z).sum()
        entries = hooks.storage.iter_swap_tensors()
        manager.launch_offload("mixed", 1)
        manager.wait_offload("mixed")
        assert len(entries) == 4
        assert sum(entry.val.untyped_storage().size() == 0 for entry in entries) == 2
        np.testing.assert_array_equal(x.asnumpy(), a)
        if not packed:
            for entry in entries:
                if entry.val.untyped_storage().size() == 0:
                    entry.val.untyped_storage().resize_(a.nbytes)
                    poison = ms.Tensor(np.full_like(a, -999))
                    entry.val.untyped_storage().copy_(poison.untyped_storage())
        manager.launch_load("mixed", 1)
        manager.wait_load("mixed")
        loss.backward()
        for grad, expected in zip((x.grad, y.grad, z.grad), (b + c, a, a)):
            np.testing.assert_array_equal(grad.asnumpy(), expected)


def test_must_save_view_protects_matching_swap(cpu_transfer) -> None:
    """A MUST_SAVE alias in a different hooks instance must protect the full tensor."""
    base = ms.Tensor(np.arange(24, dtype=np.float32).reshape(6, 4))
    saved = AsyncSaveOnCpu(policy_fn=lambda _: CheckpointPolicy.MUST_SAVE)
    swapped = AsyncSaveOnCpu(policy_fn=lambda _: CheckpointPolicy.MUST_SWAP)
    with patch.object(ms.Tensor, "device", property(lambda _: "Ascend:0")):
        alias = saved.pack_hook(base.narrow(0, 1, 3))
        swapped.pack_hook(base)
    cpu_transfer.launch_offload("mixed", 1)
    cpu_transfer.wait_offload("mixed")
    assert base.untyped_storage().size() == 96
    np.testing.assert_array_equal(alias.asnumpy(), np.arange(4, 16).reshape(3, 4))
    cpu_transfer.launch_load("mixed", 1)
    cpu_transfer.wait_load("mixed")
