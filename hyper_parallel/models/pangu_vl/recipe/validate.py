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
"""Run reproducible PanGu VL forward, backward and update checks on Ascend."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.ops import ops
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.modeling_pangu_vl import load_model


def sample(config: PanguVLConfig, length: int = 128) -> dict[str, torch.Tensor]:
    """Generate a fixed pair of packed documents with two separate images."""
    index = torch.arange(length)[None]
    ids = index % config.vocab_size
    mask = index % (length // 2) == 2
    patches = torch.randn(1, 8, 6 * config.patch_size ** 2, generator=torch.Generator().manual_seed(47))
    coords = torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]])
    return {
        "input_ids": ids, "labels": ids.masked_fill(mask, -100), "visual_mask": mask,
        "position_ids": (index % (length // 2)).unsqueeze(-1).repeat(1, 1, 3),
        "segment_starts": index % (length // 2) == 0, "pixel_values": patches,
        "patch_positions": coords.repeat(1, 2, 1), "media_ids": index[:, :8] // 4,
    }


def build(config: PanguVLConfig, recipe: str, **kwargs) -> nn.Module:
    """Use the common materialization pipeline and BF16 weights."""
    return load_model(config=config, precision_recipe=None if recipe == "bf16" else recipe,
                      model_init_dtype="bfloat16", **kwargs)


def step(model: nn.Module, batch: dict) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Require nonzero projection gradients and a real optimizer update."""
    result = model(**batch)
    result.loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in trainable):
        raise RuntimeError("Missing gradients")
    norm = nn.utils.clip_grad_norm_(trainable, 1.0, foreach=False, error_if_nonfinite=True)
    probe = model.layers[1].mlp.experts.down_proj
    grad = probe.grad.detach().float().cpu()
    before = probe.detach().clone()
    torch.optim.AdamW(trainable, lr=2e-4, foreach=False).step()
    model.update_router_bias()
    if torch.equal(before, probe) or not torch.isfinite(result.loss) or not grad.abs().sum():
        raise RuntimeError("Invalid loss, gradient or expert update")
    print(f"loss={result.loss.item():.7f} grad_norm={norm.item():.6f}")
    return result.loss.item(), result.logits.detach().cpu(), grad


def main() -> None:
    """Compare requested recipes with a BF16 run from identical weights."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipes", nargs="+", choices=("mxfp8", "fp8_block_2d", "fp8_block_2d_fused"),
                        default=["mxfp8", "fp8_block_2d", "fp8_block_2d_fused"])
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(42)
    ops.set_backends({"sinkhorn": "native"})
    config = PanguVLConfig.aligned()
    batch = {k: v.to("npu") for k, v in sample(config).items()}
    reference = build(config, "bf16")
    initial = {k: v.detach().cpu().clone() for k, v in reference.state_dict().items()}
    print("bf16")
    loss, logits, grad = step(reference, batch)
    for recipe in args.recipes:
        print(recipe)
        model = build(config, recipe)
        model.load_state_dict(initial, strict=True)
        actual_loss, actual_logits, actual_grad = step(model, batch)
        print(f"loss_delta={actual_loss - loss:.7f} "
              f"logits_cos={F.cosine_similarity(actual_logits.flatten(), logits.flatten(), dim=0):.6f} "
              f"expert_grad_cos={F.cosine_similarity(actual_grad.flatten(), grad.flatten(), dim=0):.6f}")


if __name__ == "__main__":
    main()
