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
"""Run one deterministic synthetic multimodal step using Trainer build targets."""

from pathlib import Path

import torch

from hyper_parallel.components.ops import ops
from hyper_parallel.models.build_options import get_device_type
from hyper_parallel.trainer.config.parser import load_training_config


def main() -> None:
    """Check finite loss, gradients, optimizer update and router state on one device."""
    config = load_training_config(Path(__file__).with_name("pangu_vl.yaml"))
    ops.set_backends(config.ops)
    torch.manual_seed(config.training.seed)
    device = torch.device(get_device_type())
    model = config.model.build(model_init_dtype=config.model_init_dtype).to(device)
    optimizer = config.optimizer.target.build(model=model).get_optimizer()
    ids = torch.arange(16, device=device)[None]
    mask = (ids == 2) | (ids == 10)
    positions = (ids % 8).unsqueeze(-1).expand(-1, -1, 3)
    patch_positions = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]], device=device)
    result = model(
        ids, labels=ids.masked_fill(mask, -100), position_ids=positions, segment_starts=ids % 8 == 0,
        visual_mask=mask, pixel_values=torch.randn(1, 8, 24, device=device),
        patch_positions=patch_positions.repeat(1, 2, 1), media_ids=ids[:, :8] // 4,
    )
    if not torch.isfinite(result.loss):
        raise RuntimeError("Non-finite PanGu VL loss")
    result.loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm,
                                         error_if_nonfinite=True, foreach=False)
    before = model.lm_head.weight.detach().clone()
    optimizer.step()
    model.update_router_bias()
    if torch.equal(before, model.lm_head.weight) or not torch.isfinite(model.lm_head.weight).all():
        raise RuntimeError("Expected a finite update to the language head")
    print(f"PanGu VL tiny device={device} loss={result.loss.item():.6f} grad_norm={norm.item():.6f}")


if __name__ == "__main__":
    main()
