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
"""Exercise the Trainer terminal projection with two TP and two FSDP ranks."""
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import Dataset
from transformers import Qwen3Config

from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.text_trainer import TextTrainer


class SupervisedTokens(Dataset):
    """Provide distinct DP samples with globally shifted labels and a short supervised suffix."""

    def __init__(self, **kwargs):
        self.length = kwargs["data_config"]["max_seq_len"]

    def __len__(self):
        return 128

    def __getitem__(self, index):
        tokens = np.arange(self.length + 1, dtype=np.int64) * 11 + 97 + index
        mask = np.arange(self.length) >= (self.length // 2 - index % 17)
        return {
            "input_ids": tokens[:-1] % 512,
            "labels": np.where(mask, tokens[1:] % 512, -100),
            "loss_mask": mask.astype(np.float32),
            "position_ids": np.arange(self.length, dtype=np.int64),
        }


def _config(path):
    backend = "ascendc" if importlib.util.find_spec("ascendc_cce") else "native"
    return resolve_config({
        "model": {"_target_": "hyper_parallel.models.qwen3.modeling_qwen3.load_model",
                  "pretrained_model_name_or_path": str(path), "load_base_model": False,
                  "local_files_only": True, "torch_dtype": "bfloat16", "attn_implementation": "sdpa"},
        "model_init_dtype": "bfloat16",
        "training": {"train_iters": 2, "global_batch_size": 4, "micro_batch_size": 1, "backend": "hccl",
                     "init_device": "meta", "seed": 42, "loss_aggregation": "token_weighted", "max_grad_norm": 1.0},
        "accelerator": {"tp_size": 2, "loss_parallel": True, "sequence_parallel": True},
        "fsdp_config": {"dp_shard_size": 2, "reshard_after_forward": True, "reshard_after_backward": True,
                        "mix_precision": {"param_dtype": "bfloat16", "reduce_dtype": "float32"}},
        "loss_fn": {"_target_": "hyper_parallel.components.losses.ChunkedCausalLMLoss", "chunk_size": 23},
        "ops": {"chunked_cross_entropy": backend},
        "optimizer": {"_target_": "hyper_parallel.components.optim.AdamW", "fp32_main_params": True,
                      "adamw_config": {"adamw_lr": 0.0001, "adamw_weight_decay": 0.0}},
        "lr_scheduler": {"_target_": "hyper_parallel.components.optim.MultiLRScheduler", "lr_decay_style": "constant",
                         "lr_config": {"lr": 0.0001, "lr_warmup_steps": 0}},
        "dataset": {"_target_": "tests.torch.ops._test_vocab_trainer.SupervisedTokens",
                    "data_config": {"max_seq_len": 128, "labels_are_shifted": True, "vocab_size": 512}},
        "dataloader": {"_target_": "hyper_parallel.data.batching.FixedBatchDataLoader",
                       "collate_fn": {"_target_": "hyper_parallel.data.batching.build_indexed_collate_fn"},
                       "get_batch": {"_target_": "hyper_parallel.data.batching.TextParallelBatch",
                                     "source_type": "offline"}},
        "checkpoint": {"save_ckpt": False},
    })


def test_vocab_trainer(tmp_path: Path):
    """Compare every microbatch against dense CE and require finite optimizer steps.

    Args:
        tmp_path: Rank-local directory for the synthetic model configuration.
    """
    Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, use_cache=False,
                architectures=["Qwen3ForCausalLM"], tie_word_embeddings=False, pad_token_id=510,
                bos_token_id=1, eos_token_id=2).save_pretrained(tmp_path)
    metrics = []

    class CheckedTrainer(TextTrainer):
        def train_step(self, data_iterator: Any) -> dict[str, float]:
            """Retain the loss and global gradient norm for each update.

            Args:
                data_iterator: Microbatches for one optimizer step.
            """
            result = super().train_step(data_iterator)
            metrics.append((result["loss"], result["grad_norm"]))
            return result

    trainer = CheckedTrainer(_config(tmp_path))
    head = trainer.base.model.lm_head
    group = trainer.base.mesh.device_mesh["tp"].get_group()
    expected = []

    def _gather(tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Reconstruct a dense reference on each tensor-parallel rank."""
        parts = [torch.empty_like(tensor) for _ in range(2)]
        dist.all_gather(parts, tensor.contiguous(), group=group)
        return torch.cat(parts, dim=dim)

    @torch.no_grad()
    def _reference(module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        """Compute dense loss while the local head weight is unsharded."""
        assert args[0].shape == (1, 64, 128)
        assert module.weight.shape == (256, 128)
        x, weight = _gather(args[0], 1), _gather(module.weight, 0)
        logits = F.linear(x, weight).float()
        labels = kwargs["targets"]
        if kwargs.get("loss_mask") is not None:
            labels = labels.masked_fill(~kwargs["loss_mask"].bool(), -100)
        expected.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum"))

    def _check_loss(_module: torch.nn.Module, _args: tuple, output: Any) -> None:
        """Compare the microbatch sum before trainer normalization."""
        torch.testing.assert_close(output.loss_sum, expected[-1], rtol=3e-4, atol=1e-4)

    before = head.register_forward_pre_hook(_reference, with_kwargs=True)
    after = head.register_forward_hook(_check_loss)
    try:
        trainer.train()
    finally:
        before.remove()
        after.remove()
    assert len(expected) == 4 and len(metrics) == 2
    assert all(math.isfinite(loss) and math.isfinite(norm) and norm > 0 for loss, norm in metrics)
