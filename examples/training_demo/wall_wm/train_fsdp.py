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
"""Run the ported Wall-WM modeling with HyperParallel FSDP2.

The model is sharded with ``hyper_parallel.core.fully_shard.fully_shard``.
Everything else (data pipeline, loss, optimizer, loop) is the existing wall-wm
trainer.  Only FSDP is enabled; no TP/PP/CP/EP, activation checkpointing,
prefetch, compile, or bf16 gradient reduction.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FAMILY_DIR = Path(
    os.environ.get("WALL_WM_FAMILY", PROJECT_ROOT / "hyper_parallel/models/wall_wm")
).resolve()
SRC_DIR = Path(os.environ.get("WALL_WM_SRC", "/home/s00816710/wall-wm-src")).resolve()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _bootstrap_npu() -> None:
    sys.path.insert(0, str(SRC_DIR / "npu_port"))
    import sitecustomize  # noqa: F401  pylint: disable=import-outside-toplevel


def _redirect_model_packages() -> None:
    import wall_wm.model  # noqa: F401  pylint: disable=import-outside-toplevel
    import wall_wm.model.core as core  # pylint: disable=import-outside-toplevel
    import wall_wm.model.vga as vga  # pylint: disable=import-outside-toplevel

    core.__path__.insert(0, str(FAMILY_DIR / "core"))
    vga.__path__.insert(0, str(FAMILY_DIR / "vga"))


def _install_hyper_fsdp() -> None:
    """Replace the wall-wm torch FSDP2 wrapper with HyperParallel's."""
    import torch  # pylint: disable=import-outside-toplevel
    import torch.distributed as dist  # pylint: disable=import-outside-toplevel
    from hyper_parallel import SkipDTensorDispatch, init_device_mesh  # pylint: disable=import-outside-toplevel
    from hyper_parallel.core.fully_shard.api import fully_shard as hp_fully_shard  # pylint: disable=import-outside-toplevel
    from hyper_parallel.core.fully_shard.utils import (  # pylint: disable=import-outside-toplevel
        MixedPrecisionPolicy as HyperMixedPrecisionPolicy,
    )

    from wall_wm.model.vga.modeling.modeling_wan_act import (  # pylint: disable=import-outside-toplevel
        WanTrainingModule,
    )
    from wall_wm.model.vga.modeling.wan_dit import DiTBlock  # pylint: disable=import-outside-toplevel

    def convert_to_hyper_fsdp(
        self,
        *,
        mesh=None,
        mp_policy=None,
        offload_policy=None,
        reshard_after_forward=True,
        use_dmuon=False,
        dmuon_owner_kwargs=None,
        **kwargs,
    ):
        """Shard the VGA module bottom-up with HyperParallel FSDP2."""
        del mesh, offload_policy, use_dmuon, dmuon_owner_kwargs, kwargs
        rank = dist.get_rank()
        device = torch.device(f"npu:{rank % torch.npu.device_count()}")
        torch.npu.set_device(device)

        hp_mesh = init_device_mesh("npu", (dist.get_world_size(),))
        hp_policy = HyperMixedPrecisionPolicy(
            param_dtype=getattr(mp_policy, "param_dtype", torch.bfloat16),
            reduce_dtype=getattr(mp_policy, "reduce_dtype", torch.float32),
            output_dtype=getattr(mp_policy, "output_dtype", None),
            cast_forward_inputs=getattr(mp_policy, "cast_forward_inputs", False),
        )
        if hasattr(self, "pipe"):
            self.pipe.device = device

        for name, param in list(self.named_parameters()):
            if param.dim() == 0:
                parts = name.rsplit(".", 1)
                parent = self.get_submodule(parts[0]) if len(parts) == 2 else self
                setattr(parent, parts[-1], torch.nn.Parameter(
                    param.data.unsqueeze(0), requires_grad=param.requires_grad))

        for param in self.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

        ignored_params = {p for p in self.parameters() if not p.requires_grad}

        dit = getattr(getattr(self, "pipe", None), "dit", None)
        if dit is not None:
            for child_name, child in list(dit.named_children()):
                if child_name != "blocks":
                    continue
                for idx, block in enumerate(child):
                    if isinstance(block, DiTBlock):
                        block.to(device)
                        hp_fully_shard(
                            block,
                            mesh=hp_mesh,
                            mp_policy=hp_policy,
                            reshard_after_forward=reshard_after_forward,
                            ignored_params=ignored_params,
                        )
                        print(f"[HP-FSDP2] fully_shard pipe.dit.blocks.{idx}", flush=True)

        action_transformer = getattr(getattr(self, "pipe", None), "action_transformer", None)
        if action_transformer is not None:
            action_transformer.to(device)
            hp_fully_shard(
                action_transformer,
                mesh=hp_mesh,
                mp_policy=hp_policy,
                reshard_after_forward=reshard_after_forward,
                ignored_params=ignored_params,
            )
            print("[HP-FSDP2] fully_shard pipe.action_transformer", flush=True)

        if hasattr(self, "pipe"):
            for attr in ("vae", "text_encoder", "image_encoder"):
                module = getattr(self.pipe, attr, None)
                if module is not None:
                    module.to(device=device, dtype=torch.bfloat16)

        for param in self.parameters():
            if param.device.type != "npu":
                param.data = param.data.to(device)
        for buffer in self.buffers():
            if buffer.device.type != "npu":
                buffer.data = buffer.data.to(device)

        hp_fully_shard(
            self,
            mesh=hp_mesh,
            mp_policy=hp_policy,
            reshard_after_forward=True,
            ignored_params=ignored_params,
        )
        self._dp_mesh = hp_mesh
        self._wallx_fsdp2_root_wrapped = True
        print("[HP-FSDP2] fully_shard root module; setup complete", flush=True)
        return self

    WanTrainingModule.convert_to_fsdp = convert_to_hyper_fsdp

    from wall_wm.trainer.adapters.vga_model_adapter import VGAAdapter  # pylint: disable=import-outside-toplevel
    from wall_wm.trainer.fsdp_trainer.base_trainer import DistributedTrainer  # pylint: disable=import-outside-toplevel

    original_step = DistributedTrainer.optimizer_step
    original_zero_grad = DistributedTrainer.optimizer_zero_grad

    def optimizer_step(self):
        with SkipDTensorDispatch():
            original_step(self)

    def optimizer_zero_grad(self):
        with SkipDTensorDispatch():
            original_zero_grad(self)

    DistributedTrainer.optimizer_step = optimizer_step
    DistributedTrainer.optimizer_zero_grad = optimizer_zero_grad

    # The wall-wm norm helpers special-case torch DTensors; HyperParallel uses
    # its own DTensor type. Sum the local shards and all-reduce instead.
    def _local_squared_sum(tensors, device):
        with SkipDTensorDispatch():
            total = torch.zeros((), dtype=torch.float32, device=device)
            for tensor in tensors:
                local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
                total = total + local.detach().float().pow(2).sum()
        return total

    def collect_grad_norms(self, model, step_stats, device, reduce_tensor_fn, params_sharded=False):
        del params_sharded
        groups = {}
        for name, param in model.named_parameters():
            if param.grad is None or param.grad.numel() == 0:
                continue
            group = self._component_for_name(name)
            if group is not None:
                groups.setdefault(group, []).append(param.grad)
        for group, grads in groups.items():
            squared = _local_squared_sum(grads, device)
            squared = reduce_tensor_fn(squared, average=False)
            step_stats[f"{group}_grad_norm"] = squared.sqrt().item()

    def collect_param_norms(self, model, step_stats, device, reduce_tensor_fn, params_sharded=False):
        del params_sharded
        groups = {}
        for name, param in model.named_parameters():
            if not param.requires_grad or param.numel() == 0:
                continue
            groups.setdefault(self._component_for_name(name, include_other=True), []).append(param)
        squared = {}
        for group, params in groups.items():
            value = _local_squared_sum(params, device)
            squared[group] = reduce_tensor_fn(value, average=False)
        zero = torch.zeros((), dtype=torch.float32, device=device)
        action_sq = squared.get("action", zero)
        video_sq = squared.get("video", zero)
        other_sq = squared.get("other", zero)
        step_stats["action_param_norm"] = action_sq.sqrt().item()
        step_stats["video_param_norm"] = video_sq.sqrt().item()
        step_stats["total_param_norm"] = (action_sq + video_sq + other_sq).sqrt().item()

    VGAAdapter.collect_grad_norms = collect_grad_norms
    VGAAdapter.collect_param_norms = collect_param_norms

    if not dist.is_initialized() or dist.get_rank() == 0:
        print("[wall_wm] FSDP backend: HyperParallel fully_shard", flush=True)


def main() -> None:
    if not SRC_DIR.is_dir():
        raise SystemExit(f"wall-wm source tree not found: {SRC_DIR} (set WALL_WM_SRC)")
    if not (FAMILY_DIR / "core").is_dir() or not (FAMILY_DIR / "vga").is_dir():
        raise SystemExit(f"ported wall_wm package not found: {FAMILY_DIR}")

    _bootstrap_npu()
    _redirect_model_packages()

    from wall_wm.model.vga.modeling import modeling_wan_act, wan_dit  # pylint: disable=import-outside-toplevel

    for module in (modeling_wan_act, wan_dit):
        if not Path(module.__file__).resolve().is_relative_to(FAMILY_DIR):
            raise SystemExit(f"{module.__name__} resolved outside the port: {module.__file__}")

    _install_hyper_fsdp()

    entry = SRC_DIR / "wall_wm/trainer/fsdp_trainer/train_fsdp.py"
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
