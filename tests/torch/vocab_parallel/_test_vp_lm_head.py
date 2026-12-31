# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Qwen3 Trainer regression for a TP1 vocabulary-sharded output head."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM

from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.runtime.distributed import initialize_distributed
from hyper_parallel.trainer.text_trainer import TextTrainer


class SuffixDataset(Dataset):
    """Replay pre-shifted samples including rows with no supervised token."""

    def __init__(self, **kwargs) -> None:
        """Use the requested context length."""
        self.length = kwargs["data_config"]["max_seq_len"]

    def __len__(self) -> int:
        return 256

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        count = (0, 17, 43, self.length)[index % 4]
        tokens = (np.arange(self.length + 1, dtype=np.int64) * 11 + index * 73 + 97) % 512
        positions = np.arange(self.length, dtype=np.int64)
        mask = positions >= self.length - count
        return {
            "input_ids": tokens[:-1], "labels": np.where(mask, tokens[1:], -100),
            "loss_mask": mask.astype(np.float32), "position_ids": positions,
        }


def _config(path: Path, backend: str | None, vdp: int, steps: int) -> TrainerConfig:
    world = dist.get_world_size()
    accelerator = {"vp_size": 2, "vp_lm_head": backend} if backend else {}
    return resolve_config({
        "model": {"_target_": "hyper_parallel.models.qwen3.modeling_qwen3.load_model",
                  "pretrained_model_name_or_path": str(path), "load_base_model": True,
                  "local_files_only": True, "torch_dtype": "float32", "attn_implementation": "sdpa"},
        "model_init_dtype": "float32",
        "training": {"train_iters": steps, "global_batch_size": 2 * world, "micro_batch_size": 1,
                     "backend": dist.get_backend(), "init_device": "meta", "seed": 42,
                     "loss_aggregation": "token_weighted", "max_grad_norm": 1.0},
        "accelerator": accelerator,
        "fsdp_config": {"dp_shard_size": world, "vdp_shard_size": vdp if backend else 1,
                        "reshard_after_forward": True, "reshard_after_backward": True,
                        "mix_precision": {"param_dtype": "bfloat16", "reduce_dtype": "float32",
                                          "cast_forward_inputs": False}},
        "loss_fn": ({"_target_": "hyper_parallel.components.losses.ChunkedCausalLMLoss", "chunk_size": 23}
                    if backend else {"_target_": "hyper_parallel.components.losses.ModelOutputLoss"}),
        "optimizer": {"_target_": "hyper_parallel.components.optim.AdamW", "fp32_main_params": True,
                      "replica_dedup": {"enabled": False},
                      "adamw_config": {"adamw_lr": 0.0001, "adamw_weight_decay": 0.0}},
        "lr_scheduler": {"_target_": "hyper_parallel.components.optim.MultiLRScheduler", "lr_decay_style": "constant",
                         "lr_config": {"lr": 0.0001, "lr_warmup_steps": 0}},
        "dataset": {"_target_": "tests.torch.vocab_parallel._test_vp_lm_head.SuffixDataset",
                    "data_config": {"max_seq_len": 128, "labels_are_shifted": True, "vocab_size": 512}},
        "dataloader": {"_target_": "hyper_parallel.data.batching.FixedBatchDataLoader",
                       "collate_fn": {"_target_": "hyper_parallel.data.batching.build_indexed_collate_fn"},
                       "get_batch": {"_target_": "hyper_parallel.data.batching.TextParallelBatch",
                                     "source_type": "offline"}},
        "checkpoint": {"save_ckpt": False, "checkpoint_dir": str(path / "outputs")},
    })


def _checkpoint(path: Path) -> None:
    torch.manual_seed(19)
    config = Qwen3Config.from_dict({
        "vocab_size": 512, "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "use_cache": False,
        "tie_word_embeddings": False, "pad_token_id": 510, "bos_token_id": 1, "eos_token_id": 2,
    })
    Qwen3ForCausalLM(config).save_pretrained(path)


def _full_head(param: torch.Tensor, vp: int, shards: int) -> torch.Tensor:
    """Reconstruct global row order independently of the source-layout metadata."""
    local = param.to_local() if hasattr(param, "to_local") else param
    expected = (512 // (vp * shards), 128)
    assert local.shape == expected, f"Expected local head {expected}, got {local.shape}"
    assert local.dtype == torch.float32, f"Expected FP32 optimizer storage, got {local.dtype}"
    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.detach().contiguous())
    for index in range(vp * shards, len(parts)):
        torch.testing.assert_close(parts[index], parts[index % (vp * shards)], rtol=0, atol=0)
    rows = [parts[owner + vp * shard] for owner in range(vp) for shard in range(shards)]
    return torch.cat(rows).cpu()


def _train(path: Path, backend: str | None, vdp: int, steps: int) -> dict[str, torch.Tensor]:
    """Record loss, pre-clip norm, head input gradients, reduced dW and AdamW updates."""
    return _run_trainer(_config(path, backend, vdp, steps))


def _run_trainer(config: TrainerConfig) -> dict[str, torch.Tensor]:
    """Capture the local head input gradients and the optimizer's global parameter state."""
    trainer = TextTrainer(config)
    steps = config.training.train_iters
    head = trainer.base.model.lm_head
    vp = config.accelerator.vp_size
    shards = config.fsdp_config.vdp_shard_size if vp > 1 else dist.get_world_size()
    main = head.weight.main_param
    initial = _full_head(main, vp, shards)
    inputs, grads, updates, metrics = [], [], [], []

    def _capture_input(_module, args):
        args[0].register_hook(lambda grad: inputs.append(grad.detach().float().cpu().clone()))

    def _capture_grad(_optim, _args, _kwargs):
        grads.append(_full_head(main.grad, vp, shards))

    capture_input = head.register_forward_pre_hook(_capture_input)
    capture_grad = trainer.base.optimizer.chained_optimizers[0].register_step_pre_hook(_capture_grad)
    try:
        trainer.on_train_begin()
        iterator = iter(trainer.base.train_dataloader)
        for _ in range(steps):
            values = trainer.train_step(iterator)
            metrics.append((values["loss"], values["grad_norm"]))
            updates.append(_full_head(main, vp, shards) - initial)
        trainer.on_train_end()
    finally:
        capture_input.remove()
        capture_grad.remove()
    assert len(inputs) == 2 * steps, f"Expected {2 * steps} input gradients, got {len(inputs)}"
    assert len(grads) == steps, f"Expected {steps} optimizer gradients, got {len(grads)}"
    return {"metrics": torch.tensor(metrics), "initial": initial, "dx": torch.stack(inputs),
            "dw": torch.stack(grads), "update": torch.stack(updates)}


def _compare(actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> None:
    """Account for BF16 projection and gradient rounding across different GEMM shapes."""
    for name in ("metrics", "dw", "update"):
        minimum = expected[name].flatten(1).norm(dim=1).min().item()
        assert minimum > 0, f"Expected a nonzero {name} reference each step, got min norm {minimum}"
    torch.testing.assert_close(actual["initial"], expected["initial"], atol=0, rtol=0)
    torch.testing.assert_close(actual["metrics"][:, 0], expected["metrics"][:, 0], rtol=0.001, atol=0)
    torch.testing.assert_close(actual["metrics"][:, 1], expected["metrics"][:, 1], rtol=0.015, atol=0)
    for name, limit in (("dx", 0.04), ("dw", 0.04), ("update", 0.12)):
        reference = expected[name].flatten(1)
        error = (actual[name].flatten(1) - reference).norm(dim=1)
        relative = error / reference.norm(dim=1).clamp_min(1e-12)
        assert relative.max() <= limit, f"Expected {name} relative L2 <= {limit}, got {relative.tolist()}"


def test_vp_lm_head(tmp_path: Path) -> None:
    """Compare sparse and dense sources under two-way vocabulary and FSDP sharding.

    Args:
        tmp_path: Rank-local directory for an identical synthetic Hugging Face checkpoint.
    """
    initialize_distributed("hccl")
    try:
        _checkpoint(tmp_path)
        expected = _train(tmp_path, None, 1, 2)
        zero_rows = (expected["dx"][0].flatten(0, 1).abs().sum(1) == 0).sum().item()
        valid = (0, 17, 43, 128)[dist.get_rank()]
        assert zero_rows == 128 - valid, f"Expected {128 - valid} unsupervised rows, got {zero_rows}"
        for shards in (2, 1):
            _compare(_train(tmp_path, "native", shards, 2), expected)
        if find_spec("ascendc_cce") is not None:
            for backend in ("ascendc", "ascendc_full"):
                _compare(_train(tmp_path, backend, 2, 2), expected)
    finally:
        dist.destroy_process_group()
