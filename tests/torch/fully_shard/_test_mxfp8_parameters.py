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
"""Real Gloo collectives for persistent MXFP8, with CPU native-kernel doubles."""

from unittest.mock import patch

import torch
import torch.distributed as dist

from hyper_parallel import init_device_mesh
from hyper_parallel.components.optim.mxfp8_parameters import prepare_mxfp8_optimizer
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from tests.common.mxfp8_fixtures import MXFP8WeightModule, cpu_mxfp8_matmul
from tests.torch.utils import init_dist_gloo


def _build(mesh, dtype, main):
    model = MXFP8WeightModule(dtype)
    with patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
        fully_shard(model, mesh=mesh, mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.float32))
    optimizer = prepare_mxfp8_optimizer(
        ChainedOptimizer(model, {"adamw": AdamW(model.parameters(), lr=0.01)}), model, fp32_main_params=main,
    )
    return model, optimizer


def test_mxfp8_gloo_training_and_resume() -> None:
    """
    Feature: Persistent MXFP8 weights with FSDP.
    Description: Compare fresh-instance resume and exact floating updates across two real ranks.
    Expectation: Both ranks preserve exact resumed first loss and next parameter update.
    """
    init_dist_gloo()
    try:
        mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
        inputs = torch.linspace(-1, 1, 256).reshape(4, 64).bfloat16().requires_grad_()
        with patch("hyper_parallel.components.quantization.functional.mxfp8_linear_func.mxfp8_matmul",
                   side_effect=cpu_mxfp8_matmul), \
                patch("hyper_parallel.core.optimizer.optimizer.get_current_device", return_value=torch.device("cpu")):
            for main, dtype in ((True, torch.float32), (True, torch.bfloat16), (True, torch.float16),
                                (False, torch.float32), (False, torch.bfloat16)):
                model, optimizer = _build(mesh, dtype, main)
                for _ in range(2):
                    model(inputs).float().square().mean().backward()
                    optimizer.step()
                    optimizer.zero_grad()
                saved_low = model.weight.to_local().row_data.clone()
                saved_update = optimizer.optimizer_param_by_model_param[model.weight].to_local().clone()
                saved = build_staged_state_dict({"model": model.state_dict(), "optimizer": optimizer.state_dict()})
                expected_loss = model(inputs).float().square().mean()
                expected = expected_loss.detach().clone()
                expected_loss.backward()
                optimizer.step()
                expected_update = optimizer.optimizer_param_by_model_param[model.weight].to_local().clone()
                resumed, resumed_optimizer = _build(mesh, dtype, main)
                resumed.load_state_dict(saved["model"])
                resumed_optimizer.load_state_dict(saved["optimizer"])
                torch.testing.assert_close(resumed_optimizer.optimizer_param_by_model_param[resumed.weight].to_local(),
                                           saved_update, rtol=0, atol=0)
                torch.testing.assert_close(resumed.weight.to_local().row_data, saved_low, rtol=0, atol=0,
                                           msg=f"low {main=} {dtype=}")
                actual_loss = resumed(inputs).float().square().mean()
                torch.testing.assert_close(actual_loss.detach(), expected, rtol=0, atol=0)
                actual_loss.backward()
                resumed_optimizer.step()
                actual_update = resumed_optimizer.optimizer_param_by_model_param[resumed.weight].to_local()
                torch.testing.assert_close(actual_update, expected_update, rtol=0, atol=0)
                resumed_optimizer.zero_grad()
    finally:
        clear_device_mesh_cache()
        dist.destroy_process_group()
