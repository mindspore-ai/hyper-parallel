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
"""Single-NPU checks for physical quantized activation offload and restore."""

import pytest
import torch
import torch_npu

from hyper_parallel.components.quantization.tensor import MXFP8Tensor
from hyper_parallel.core.activation_memory.swap import SwapManager
from hyper_parallel.core.activation_memory.wrapper import AsyncSaveOnCpu, swap_tensor_wrapper


@pytest.mark.parametrize("group_swap", [False, True])
@pytest.mark.parametrize("saved_hook", [False, True])
@pytest.mark.parametrize("data_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_quantized_activation_round_trip(group_swap: bool, saved_hook: bool, data_dtype: torch.dtype) -> None:
    """Restore activation bytes and scales after releasing their original NPU storage."""
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU for asynchronous activation transfers")
    torch_npu.npu.set_device(0)
    manager = SwapManager()
    name = f"quantized-activation-{group_swap}-{saved_hook}-{data_dtype}"
    previous = manager.get_current_group_name()
    manager.ensure_group(name)
    manager.set_current_group_name(name)
    data = torch.arange(8192, dtype=torch.int32).to(torch.uint8).reshape(64, 128)
    expected_data = data.clone()
    expected_scale = torch.arange(256, dtype=torch.float32).reshape(64, 4)
    activation = MXFP8Tensor(
        shape=(64, 128), dtype=torch.bfloat16, quantizer=None,
        col_data=data.to("npu").view(data_dtype), col_scale=expected_scale.to("npu"),
    )
    try:
        if saved_hook:
            hooks = AsyncSaveOnCpu(group_swap=group_swap)
            restored = hooks.pack_hook(activation)
        else:
            restored = swap_tensor_wrapper(activation, tag=name, group_swap=group_swap)
        manager.launch_offload(name)
        manager.wait_offload(name)
        assert restored.col_data.untyped_storage().size() == 0
        assert restored.col_scale.untyped_storage().size() == 0
        manager.launch_load(name)
        manager.wait_load(name)
        torch.npu.synchronize()
        torch.testing.assert_close(restored.col_data.view(torch.uint8).cpu(), expected_data, rtol=0, atol=0)
        torch.testing.assert_close(restored.col_scale.cpu(), expected_scale, rtol=0, atol=0)
        assert restored.dtype == torch.bfloat16
        assert restored.shape == (64, 128)
        assert restored.row_data is None
    finally:
        manager.abort_group(name)
        manager.set_current_group_name(previous)
