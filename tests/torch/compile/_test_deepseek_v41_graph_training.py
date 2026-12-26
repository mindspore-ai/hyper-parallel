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
"""Train a small DeepSeek-V4.1 model through the packaged graph-mode recipe."""

import json
import math
import os
import time
import traceback
from collections import Counter
from contextlib import ExitStack
from importlib.resources import files
from pathlib import Path
from typing import Any, Optional, TextIO
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import yaml
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import PreTrainedTokenizerFast

from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.distributed.expert_parallel import experts
from hyper_parallel.distributed.vocab_parallel import routing
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.trainer.vlm_trainer import VLMTrainer
from tests.torch.compile._fsdp_replay import (
    ReplayCommunication, check_gather_order, compare_windows, expected_events, logical_shard, shard_abs_max,
)


_TRAIN_STEPS = 2
_SEQUENCE_LENGTH = 64
_VOCAB_SIZE = 128
_RECIPE = "examples/dsv41_graph/train_demo_graph_muon.yaml"


def _write_model_assets(directory: Path) -> dict:
    """Create a reduced-width V4.1 config with SWA, compressed source, and reuse layers."""
    text_config = {
        "vocab_size": _VOCAB_SIZE,
        "hidden_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "partial_rotary_factor": 0.25,
        "q_lora_rank": 64,
        "o_lora_rank": 64,
        "o_groups": 2,
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1.0e-6,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "tie_word_embeddings": False,
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "rope_parameters": None,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 8,
        "v41_compress_ratios": [0, 0, 2, 2],
        "compress_rope_theta": 160000.0,
        "v41_kv_source_layer_ids": [2],
        "v41_index_source_layer_ids": [2],
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1.0e-6,
        "v41_engram_layer_ids": [1],
        "v41_engram_head_dim": 8,
    }
    text_config.update(
        pad_token_id=0, bos_token_id=1, eos_token_id=2, v41_image_token_id=3,
        v41_candidate_source_layer_id=-1, v41_candidate_topk_blocks=0, v41_candidate_block_size=1,
        v41_vision_enabled=False, v41_vision_num_hidden_layers=1, v41_vision_hidden_size=32,
        v41_vision_num_attention_heads=4, v41_vision_intermediate_size=64, v41_vision_patch_size=14,
        v41_vision_rope_theta=10000.0, v41_vision_downsample_ratio=3, v41_vision_max_image_tokens=64,
        v41_vision_min_pixels=196, v41_vision_max_wh_ratio=None,
    )
    assets = {
        "source_model_type": "deepseek_v41",
        "num_hidden_layers": 4,
        "layer_ids": [1],
        "bucket_base": 16,
        "max_ngram_size": 3,
        "num_heads": 2,
        "head_dim": 8,
        "primes": [[[17, 19], [23, 29]]],
        "num_embeddings": [88],
        "table_pad_multiple": 8,
        "multipliers": [[101, 103, 107]],
        "token_map": list(range(_VOCAB_SIZE)),
        "pad_token_id": 0,
    }
    (directory / "engram.json").write_text(json.dumps(assets), encoding="utf-8")
    return text_config


def _write_packing_inputs(directory: Path) -> Path:
    """Generate short documents that must share each packed row."""
    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
    vocab.update({f"word{token_id}": token_id for token_id in range(4, _VOCAB_SIZE)})
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]",
    )
    tokenizer.save_pretrained(directory)

    data_path = directory / "train.jsonl"
    with data_path.open("w", encoding="utf-8") as stream:
        for row in range(64):
            text = " ".join(f"word{4 + (row * 16 + offset) % (_VOCAB_SIZE - 4)}" for offset in range(16))
            stream.write(json.dumps({"text": text}) + "\n")
    return data_path


def _build_config(directory: Path, cp_size: int = 1, *, vision: bool = False,
                  accumulation: Optional[tuple[int, str, str]] = None) -> TrainerConfig:
    """Use the packaged recipe with a small workload for text and image training."""
    model_config = _write_model_assets(directory)
    data_path = _write_packing_inputs(directory)
    recipe = files("hyper_parallel.compile").joinpath(*_RECIPE.split("/"))
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    # FP32 states need the Torch formula; OpSelect does not filter backends by dtype.
    config.setdefault("ops", {})["mhc_post"] = "native"
    model_config["moe_aux_loss_coeff"] = config["model"]["config"]["moe_aux_loss_coeff"] if cp_size > 1 else 0.0
    config["model"].update(config=model_config, engram_assets_path=str(directory / "engram.json"))
    config["training"]["max_steps"] = _TRAIN_STEPS
    config["dataset"]["data_path"] = str(data_path)
    config["dataset"]["model_assets"]["tokenizer"]["pretrained_model_name_or_path"] = str(directory)
    config["dataset"]["data_config"].update(max_seq_len=_SEQUENCE_LENGTH, cache_dir=str(directory / "cache"))
    config["dataloader"]["min_buffered_samples"] = 8
    config["accelerator"]["cp_size"] = cp_size
    if cp_size == 1 and not vision:
        # TextTrainer initializes HCCL after configuration resolution.
        world = int(os.environ["WORLD_SIZE"])
        if world not in (4, 8):
            raise ValueError(f"Expected 4 or 8 V4.1 text workers, got {world}")
        shards = world // 2
        config["fsdp_config"].update(dp_shard_size=shards, edp_shard_size=shards)
        config["training"]["global_batch_size"] = shards * (accumulation[0] if accumulation else 2)
    if accumulation is not None:
        _, policy, backend = accumulation
        graph = backend == "graph"
        config["training"]["enable_full_determinism"] = True
        config["compile"].update(enabled=graph, use_joint_graph=graph, dynamic=graph)
        config["fsdp_config"].update(requires_grad_sync=policy == "default", reshard_after_backward=policy == "default",
                                     mix_precision={"reduce_dtype": "float32"})
    elif cp_size == 1:
        # Preserve the original smoke test. CP uses the recipe's BF16 and router loss.
        config["model_init_dtype"] = "float32"
        config["model"]["torch_dtype"] = "float32"
    else:
        config["training"].update(global_batch_size=1, enable_full_determinism=True)
        if cp_size == 2:
            config["accelerator"].update(tp_size=1, ep_size=1, sequence_parallel=False)
            config["fsdp_config"].update(dp_shard_size=1, edp_shard_size=1)
    if vision:
        _configure_images(config, directory)
    return resolve_config(config)


class _TrainingObserver(Callback):
    """Inspect packed inputs and training state before process-group teardown."""

    checked_batches = 0

    def on_micro_step_begin(self, state: TrainerState, micro_batch: dict[str, Any], **kwargs: Any) -> None:
        """Require multiple aligned documents in the actual forward input."""
        del state, kwargs
        boundaries = micro_batch["packed_seq_params"].document_boundaries()
        assert len(boundaries) >= 4, f"Expected multiple packed documents, got boundaries {boundaries}"
        assert boundaries[0] == 0 and boundaries[-1] == _SEQUENCE_LENGTH, f"Invalid packed row: {boundaries}"
        assert all(boundary % 2 == 0 for boundary in boundaries), f"Unaligned compression blocks: {boundaries}"
        self.checked_batches += 1

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: dict[str, float], grad_norm: float, **kwargs: Any
    ) -> None:
        """Both CP2 ranks must retain identical full weights after every update."""
        del state, loss, loss_dict, grad_norm, kwargs
        if self.mesh.cp_size == 2:
            weights = torch.cat([p.detach().flatten() for p in self.trainer.model.parameters() if p.requires_grad])
            replicas = [torch.empty_like(weights) for _ in range(2)]
            dist.all_gather(replicas, weights)
            torch.testing.assert_close(replicas[0], replicas[1], rtol=0, atol=0)

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Check graph and optimizer state while all distributed ranks are live."""
        del state, kwargs
        _check_compiled_training(self.trainer)


def _check_compiled_training(trainer: BaseTrainer) -> None:
    """Verify recomputation and learned compressor and indexer updates."""
    compiler = trainer.graph_compiler
    assert compiler is not None, "Expected a GraphCompiler after training"
    joint_graph = compiler._joint_graph  # pylint: disable=protected-access
    assert joint_graph is not None, "Expected a captured joint graph after training"
    graph_module = joint_graph.graph_module
    if trainer.mesh.dp_shard_size > 1:
        assert graph_module.fsdp_sharded_param_names, "Expected FSDP parameter shards in the captured graph"
    assert any(node.meta.get("ac_recomputed") for node in graph_module.graph.nodes), (
        "Expected activation recomputation in the captured graph"
    )

    muon_names = {
        parameter.model_name
        for optimizer in trainer.optimizer.chained_optimizers
        if isinstance(optimizer, Muon)
        for parameter, state in optimizer.state.items()
        if "momentum_buffer" in state
    }
    components = ("compressor", "indexer")
    # Muon keeps momentum only on its assigned owner ranks for replicated parameters.
    updated = torch.tensor(
        [any(f".{component}." in name for name in muon_names) for component in components],
        dtype=torch.int32,
        device=next(trainer.model.parameters()).device,
    )
    dist.all_reduce(updated, op=dist.ReduceOp.MAX)
    missing = [component for component, active in zip(components, updated.tolist(), strict=True) if not active]
    assert not missing, f"Expected Muon gradient updates for the DSA modules {missing}"


@pytest.mark.parametrize("cp_size", [1, 2, 4])
def test_deepseek_v41_graph_training(tmp_path: Path, cp_size: int) -> None:
    """Run two optimizer steps from packed text with the actual V4.1 model."""
    trainer = TextTrainer(_build_config(tmp_path, cp_size))
    with ExitStack() as stack:
        if cp_size == 1:
            assert trainer.base.num_micro_batches == 2
            packing = _AccumulationObserver(trainer.base, stack, torch.float32)
        else:
            packing = _TrainingObserver(trainer.base)
        trainer.base._callbacks.append(packing)  # pylint: disable=protected-access
        trainer.train()
    if cp_size == 1:
        assert len(packing.windows) == _TRAIN_STEPS
        packing.report("test_deepseek_v41_graph_training[1]")

    model = trainer.base.model
    assert isinstance(model, DeepseekV41ForCausalLM), f"Expected DeepSeek-V4.1, got {type(model).__name__}"
    step = trainer.base.state.global_step
    assert step == _TRAIN_STEPS, f"Expected {_TRAIN_STEPS} optimizer steps, got {step}"
    expected_batches = _TRAIN_STEPS * trainer.base.num_micro_batches
    assert packing.checked_batches == expected_batches, (
        f"Checked {packing.checked_batches} of {expected_batches} batches"
    )


def _configure_images(config: dict, directory: Path) -> None:
    """Use the Omni training path with two images per sample and a moving first image."""
    metadata = {
        "vision_n_layers": 1, "vision_patch_size": 14, "vision_min_pixels": 196,
        "vision_downsample_ratio": 3, "vision_max_n_token": 16, "image_token_id": 3,
    }
    (directory / "inference").mkdir()
    (directory / "inference/config.json").write_text(json.dumps(metadata), encoding="utf-8")
    data = directory / "images.jsonl"
    with data.open("w", encoding="utf-8") as stream:
        for row in range(32):
            image = directory / f"{row}.png"
            Image.new("RGB", (84, 84), (row * 7, 160, 210)).save(image)
            other = directory / f"{row}-second.png"
            Image.new("RGB", (84, 84), (240, 100, row * 7)).save(other)
            words = [f"word{4 + row + i}" for i in range(32)]
            split = 2 + row % 12
            second = 16 + row // 12
            texts = [" ".join(words[:split]), None, " ".join(words[split:second]), None, " ".join(words[second:])]
            record = {"texts": texts, "images": [None, str(image), None, str(other), None]}
            stream.write(json.dumps(record) + "\n")
    config["model"]["config"]["v41_vision_enabled"] = True
    config["training"]["global_batch_size"] = 2
    # Keep the recipe's EP route. Torch 2.10 requires BF16 for the default grouped_mm expert path.
    config["accelerator"].update(tp_size=1, ep_size=2, sequence_parallel=False)
    config["fsdp_config"].update(dp_shard_size=2, edp_shard_size=1)
    config["plan_overrides"].append({
        "match": "model",
        "params": {name: {"tp": "replicate"} for name in ("image_start", "image_end", "image_newline")},
    })
    # Distributed test bundles include the installed graph recipe but omit repository-level demos.
    adapter = "hyper_parallel.models.deepseek_v41.data"
    config["dataset"] = {
        "_target_": "hyper_parallel.data.omni.build_dataset.build_online_omni_mapping_dataset",
        "training_mode": "pretrain",
        "data_path": str(data),
        "data_config": {"max_seq_len": _SEQUENCE_LENGTH},
        "model_assets": {
            "_target_": f"{adapter}.processor.build_deepseek_v41_processor",
            "config_path": str(directory),
        },
        "data_transform": {
            "_target_": f"{adapter}.processor.build_deepseek_v41_omni_transform",
            "sample_format": "interleaved",
            "sample_alignment_size": 2,
        },
    }
    config["dataloader"] = {
        "_target_": "hyper_parallel.data.batching.OmniPackingLoader",
        "collate_fn": {"_target_": "hyper_parallel.data.batching.build_omni_collate_fn"},
        "get_batch": {
            "_target_": "hyper_parallel.data.batching.OmniParallelBatch",
            "runtime_input_adapter": {
                "_target_": f"{adapter}.processor.DeepseekV41Runtime",
                "compress_ratios": [2],
            },
        },
        "sampler_type": "single",
        "min_buffered_samples": 20,
    }


class _ReplayInsertion(TorchDispatchMode):
    """Check the actual joint graph write against the current batch's raw spans."""

    def __init__(self, starts: list[int], grids: list[list[int]]) -> None:
        super().__init__()
        self.starts = starts
        self.lengths = [height * (width + 1) + 2 for height, width in grids]
        self.checked = False

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Optional[dict] = None) -> Any:
        del types
        output = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.index_copy.default and args[0].shape[0] == _SEQUENCE_LENGTH:
            # Ignore the graph's destination indices. Reassemble both image blocks
            # and the intervening text using only the uncompiled batch coordinates.
            text, _, _, blocks = args
            left, right = blocks.split(self.lengths)
            first, second = self.starts
            assert not torch.equal(left, right), f"Expected different image blocks at {first} and {second}"
            expected = torch.cat((text[:first], left, text[first + len(left):second], right,
                                  text[second + len(right):]))
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            self.checked = True
        return output


class _VisionObserver(Callback):
    """Verify loop reuse and updates on both sides of the image insertion."""

    def __init__(self, trainer: BaseTrainer, stack: ExitStack) -> None:
        super().__init__(trainer)
        self.graph = None
        self.previous = {}
        self.stack = stack
        self.starts = None
        self.replay = None

    def on_micro_step_begin(self, state: TrainerState, micro_batch: dict[str, Any], **kwargs: Any) -> None:
        """Observe only replay so the initial graph capture remains uninstrumented."""
        del state, kwargs
        starts = micro_batch["image_token_starts"].tolist()
        if self.graph is not None:
            assert starts != self.starts, f"Expected image positions to move from {self.starts}, got {starts}"
            grids = micro_batch["image_llm_grid_hw"].tolist()
            self.replay = self.stack.enter_context(_ReplayInsertion(starts, grids))
        self.starts = starts

    def on_micro_step_end(self, state: TrainerState, loss_dict: dict[str, Any], **kwargs: Any) -> None:
        """Require the replayed graph to execute the checked image insertion."""
        del loss_dict, kwargs
        if self.graph is not None:
            self.stack.close()
            assert self.replay.checked, f"Missing image insertion during replay at step {state.global_step}"

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: dict[str, float], grad_norm: float, **kwargs: Any
    ) -> None:
        """Check the captured graph and live parameters after each Muon step."""
        del loss_dict, kwargs
        assert math.isfinite(loss) and math.isfinite(grad_norm), f"loss={loss}, grad_norm={grad_norm}"
        graph = self.trainer.graph_compiler._joint_graph.graph_module  # pylint: disable=protected-access
        assert graph.fsdp_sharded_param_names, f"Missing FSDP shards at step {state.global_step}"
        params = dict(self.trainer.model.named_parameters())
        keys = ("model.vision.patch_embed.proj.weight", "model.aligner.w1.weight", "lm_head.weight")
        if self.graph is not None:
            assert graph is self.graph, f"Expected graph reuse at step {state.global_step}"
            for name in keys:
                delta = (params[name].detach() - self.previous[name]).abs().max().item()
                assert math.isfinite(delta) and delta > 0, f"Expected a finite update for {name}, got {delta}"
        self.graph = graph
        self.previous = {name: params[name].detach().clone() for name in keys}


def test_deepseek_v41_vlm_graph_training(tmp_path: Path) -> None:
    """Run two FSDP optimizer steps through native VLMTrainer and GraphCompiler."""
    trainer = VLMTrainer(_build_config(tmp_path, vision=True))
    with ExitStack() as stack:
        observer = _VisionObserver(trainer.base, stack)
        trainer.base._callbacks.append(observer)  # pylint: disable=protected-access
        trainer.train()
    step = trainer.base.state.global_step
    assert step == _TRAIN_STEPS and observer.graph is not None, f"Expected {_TRAIN_STEPS} graph steps, got {step}"


def _snapshot(value: torch.Tensor) -> torch.Tensor:
    local = value.to_local() if hasattr(value, "to_local") else value
    return local.detach().cpu().clone()


def _trace_exchange(module: Any, name: str, log: TextIO) -> Any:
    """Record eager routing boundaries without reading device tensors or adding waits."""
    original = getattr(module, name)

    def traced(tensor, *args, **kwargs):
        label = f"{module.__name__.split('.')[-1]}.{name}"
        details = f"shape={tuple(tensor.shape)} dtype={tensor.dtype} stream={torch.npu.current_stream()}"
        if not name.endswith("split_sizes"):
            group = kwargs["group"] if "group" in kwargs else args[-1]
            details += f" ranks={dist.get_process_group_ranks(group)}"
            if name.endswith("all_to_all"):
                details += f" send={args[0]} recv={args[1]}"
        print(f"{time.monotonic_ns()} {label} begin {details}", file=log)
        result = original(tensor, *args, **kwargs)
        # Only split_sizes has already materialized its result on the host.
        print(f"{label} returned {result if isinstance(result, list) else ''}", file=log)
        return result

    return patch.object(module, name, traced)


class _AccumulationTrainer(TextTrainer):
    """Record the backward loss before the Trainer applies step normalization."""

    def __init__(self, config: TrainerConfig, log: TextIO) -> None:
        super().__init__(config)
        self.log = log
        self.micro_losses = []

    def forward_backward_step(self, data_iterator: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Keep the real Trainer path for both eager and joint graph execution."""
        step = self.base.state.global_step + 1
        micro = len(self.micro_losses) % self.base.num_micro_batches
        print(f"step={step} micro={micro} begin", file=self.log)
        loss, metrics = super().forward_backward_step(data_iterator)
        self.micro_losses.append(_snapshot(loss))
        print(f"step={step} micro={micro} backward_loss={self.micro_losses[-1].item()}", file=self.log)
        return loss, metrics


class _AccumulationObserver(_TrainingObserver):
    """Compare local optimizer shards while training groups are still active."""

    def __init__(self, trainer: BaseTrainer, stack: ExitStack, dtype: torch.dtype = torch.bfloat16,
                 progress: Optional[TextIO] = None) -> None:
        super().__init__(trainer)
        self.stack = stack
        self.progress = progress
        self.graph = None
        self.variants = {}
        self.executions = []
        self.trace = None
        self.windows = []
        self.rank = dist.get_rank()
        world = dist.get_world_size()
        assert world in (4, 8) and self.mesh.tp_size == self.mesh.ep_size == 2 and self.mesh.sequence_parallel
        assert self.mesh.dp_size == self.mesh.dp_shard_size == self.mesh.edp_shard_size == world // 2
        assert trainer.config.training.micro_batch_size == 1
        assert trainer.config.training.global_batch_size == self.mesh.dp_size * trainer.num_micro_batches
        dense = tuple(self.mesh.fsdp_non_moe_mesh["fsdp_shard"].rank_list)
        expert = tuple(self.mesh.fsdp_moe_mesh["edp_shard"].rank_list)
        assert len(dense) == len(expert) == world // 2 and self.rank in dense and self.rank in expert
        self.data_ranks = dense
        self.summary = [f"rank={self.rank} world={world} TP2/SP EP2 DP={dense} EDP={expert} dtype={dtype} "
                        f"M={trainer.num_micro_batches} global_batch={trainer.config.training.global_batch_size}"]
        self.rows = []
        self.weights = {name: param for name, param in trainer.model.named_parameters()
                        if ".indexer." in name and param.ndim == 2 and param.requires_grad}
        assert self.weights and any(p.dtype == dtype for p in self.weights.values())
        self.start = 0.0
        # The initial snapshot precedes lazy compilation. The meta initialization
        # plan already describes the physical shards used throughout replay.
        self.shards = getattr(trainer.model, "_graph_init_shards", {})
        self.previous = self._weights()
        empty = {name: tuple(value.shape) for name, value in self.previous.items() if not value.numel()}
        self.summary.append(f"empty_indexer_shards={empty}")
        self.rows.append(self.previous)

    def report(self, case: str) -> None:
        """Publish per-rank measurements even when the launcher captures stdout."""
        report = "\n".join([case, *self.summary])
        print(report)
        if "HP_ACCUMULATION_RESULTS" in os.environ:
            path = Path(os.environ["HP_ACCUMULATION_RESULTS"]) / f"{case}-{self.rank}.txt"
            path.write_text(report, encoding="utf-8")

    def _weights(self) -> dict:
        return {name: logical_shard(_snapshot(param), self.shards.get(name)) for name, param in self.weights.items()}

    def on_step_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Time complete synchronized updates including diagnostic overhead."""
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        self.start = time.perf_counter()

    def on_micro_step_begin(self, state: TrainerState, micro_batch: dict[str, Any], **kwargs: Any) -> None:
        """Require distinct rank data and record the exact packed token sequence."""
        super().on_micro_step_begin(state, micro_batch, **kwargs)
        tokens = micro_batch["input_ids"].contiguous()
        peers = [torch.empty_like(tokens) for _ in range(dist.get_world_size())]
        dist.all_gather(peers, tokens)
        assert any(not torch.equal(peers[0], peer) for peer in peers[1:])
        assert any(not torch.equal(tokens, peers[peer]) for peer in self.data_ranks)
        boundaries = micro_batch["packed_seq_params"].document_boundaries()
        self.summary.append(f"batch={self.checked_batches} boundaries={boundaries} token_sum={tokens.sum().item()}")
        if self.progress is not None:
            print(self.summary[-1], file=self.progress)
        self.rows.append(_snapshot(tokens))
        compiler = self.trainer.graph_compiler
        if compiler is not None:
            compiler.add_post_compile_hook(self._begin_execution)

    def _begin_execution(self) -> None:
        # Exclude tracing and pass-time collectives even on the lazy first call.
        if self.progress is not None:
            print(f"batch={self.checked_batches} graph ready for execution", file=self.progress)
        compiler = self.trainer.graph_compiler
        window = compiler._gradient_window
        assert window is not None and window.variants[False, False] is compiler.joint_graph.graph_module
        config = self.trainer.config.fsdp_config
        count = self.trainer.num_micro_batches
        step, micro = divmod(self.checked_batches - 1, count)
        last = micro == count - 1
        key = (not config.requires_grad_sync and not last, not config.reshard_after_backward and micro > 0)
        module = window.variants[key]
        if not self.variants:
            self.variants = window.variants.copy()
            for variant, graph in self.variants.items():
                result = check_gather_order(graph, reshard=config.reshard_after_backward, reuse=variant[1])
                self.summary.append(f"variant={variant} {result}")
        assert module is self.variants[key]

        def record_execution(actual, args):
            assert actual is module and args[-1] is window
            assert window.last == last and (window.delay and not window.last, bool(window.gathers)) == key
            self.executions.append(key)
            self.summary.append(f"step={step + 1} micro={micro} executed={key} topology_checked=True")

        self.stack.enter_context(module.register_forward_pre_hook(record_execution))
        self.trace = self.stack.enter_context(ReplayCommunication())

    def on_micro_step_end(self, state: TrainerState, loss_dict: dict[str, Any], **kwargs: Any) -> None:
        """Check reduction timing and save named metrics and local gradients."""
        self.stack.close()
        compiler = self.trainer.graph_compiler
        count = self.trainer.num_micro_batches
        micro = (self.checked_batches - 1) % count
        config = self.trainer.config.fsdp_config
        sync = config.requires_grad_sync or micro == count - 1
        if compiler is not None:
            assert compiler.is_compiled
            assert len(self.executions) == self.checked_batches
            window = compiler._gradient_window
            assert bool(window.full) == (not sync)
            assert bool(window.gathers) == (not config.reshard_after_backward and micro < count - 1)
            if self.graph is None:
                self.graph = compiler.joint_graph
            else:
                assert compiler.joint_graph is self.graph
            gather = config.reshard_after_backward or micro == 0
            launches = self.trace.verify(expected_events(compiler, gather, sync))
            if micro == 0:
                self.windows.append(Counter())
            self.windows[-1].update(launches)
            totals = Counter()
            for (op, _, ranks, _, dtype), number in launches.items():
                totals[op, ranks, dtype] += number
            self.summary.append(f"micro={micro} waited={dict(totals)}")
        grads = {name: logical_shard(_snapshot(param.grad), self.shards.get(name))
                 for name, param in self.weights.items() if param.grad is not None}
        assert bool(grads) == sync
        assert all(torch.isfinite(grad).all() for grad in grads.values())
        metrics = {name: _snapshot(value) for name, value in loss_dict.items()}
        assert all(torch.isfinite(value).all() for value in metrics.values())
        self.rows.append((metrics, grads))
        grad_max = shard_abs_max(grads)
        self.summary.append(f"metrics={metrics} sync={sync} indexer_grad_max={grad_max}")

    def on_step_end(self, state: TrainerState, loss: float, grad_norm: float, **kwargs: Any) -> None:
        """Require a real update and report memory and post-warmup timing."""
        torch.npu.synchronize()
        elapsed = time.perf_counter() - self.start
        peak = torch.npu.max_memory_allocated()
        assert math.isfinite(loss) and math.isfinite(grad_norm)
        for parameter in self.weights.values():
            if parameter.grad is not None:
                assert not torch.count_nonzero(_snapshot(parameter.grad))
        updated = self._weights()
        assert any(not torch.equal(value, self.previous[name]) for name, value in updated.items())
        assert all(torch.isfinite(value).all() for value in updated.values())
        delta = shard_abs_max(updated, self.previous)
        self.summary.append(f"step={state.global_step} loss={loss} grad_norm={grad_norm} indexer_delta={delta} "
                            f"cleared=True seconds={elapsed:.6f} peak_bytes={peak}")
        if self.progress is not None:
            print(self.summary[-1], file=self.progress)
        self.rows.append((loss, torch.tensor(grad_norm, dtype=torch.float32), updated))
        self.previous = updated

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Verify optimizer ownership and graph scheduling before teardown."""
        if self.trainer.graph_compiler is not None:
            super().on_train_end(state, **kwargs)


@pytest.mark.parametrize("backend", ["eager", "graph"])
@pytest.mark.parametrize("policy", ["default", "retain"])
@pytest.mark.parametrize("count", [1, 2])
def test_deepseek_v41_fsdp_gradient_accumulation(tmp_path: Path, count: int, policy: str, backend: str) -> None:
    """Replay identical packed rows and compare per-rank BF16 sharded training."""
    case = f"test_deepseek_v41_fsdp_gradient_accumulation[{count}-{policy}-{backend}]"
    directory = Path(os.environ["HP_ACCUMULATION_RESULTS"])
    progress = directory / f"{case}-{os.environ['RANK']}.log"
    # A peer can be killed by torchrun before its pytest traceback is emitted.
    with progress.open("w", encoding="utf-8", buffering=1) as log:
        try:
            _run_accumulation(tmp_path, count, policy, backend, case, log)
        except Exception:
            traceback.print_exc(file=log)
            raise


def _run_accumulation(tmp_path: Path, count: int, policy: str, backend: str, case: str, log: TextIO) -> None:
    print(f"{case} pid={os.getpid()} initializing", file=log)
    trainer = _AccumulationTrainer(_build_config(tmp_path, accumulation=(count, policy, backend)), log)
    assert (trainer.base.graph_compiler is not None) == (backend == "graph")
    assert trainer.base.num_micro_batches == count
    path = Path(os.environ["HP_ACCUMULATION_RESULTS"]) / f"{count}-{policy}-{dist.get_rank()}.pt"
    communication = path.with_name(f"{count}-communication-{dist.get_rank()}.pt")
    with ExitStack() as training, ExitStack() as stack:
        observer = _AccumulationObserver(trainer.base, stack, progress=log)
        print(observer.summary[0], file=log)
        if backend == "eager":
            for name in ("ep_exchange_counts", "ep_split_sizes", "ep_all_to_all"):
                training.enter_context(_trace_exchange(experts, name, log))
            for name in ("exchange_counts", "split_sizes", "ragged_all_to_all"):
                training.enter_context(_trace_exchange(routing, name, log))
            training.enter_context(trainer.base.model.register_forward_hook(
                lambda *_: print("model forward returned", file=log)
            ))
        trainer.base._callbacks.append(observer)  # pylint: disable=protected-access
        trainer.train()
        print("training returned", file=log)
    assert trainer.base.state.global_step == _TRAIN_STEPS
    assert observer.checked_batches == len(trainer.micro_losses) == count * _TRAIN_STEPS
    assert all(torch.isfinite(value).all() for value in trainer.micro_losses)
    observer.rows.append(trainer.micro_losses)
    observer.summary.append(f"backward_losses={[loss.item() for loss in trainer.micro_losses]}")
    if backend == "eager":
        torch.save(observer.rows, path)
    else:
        assert len(observer.windows) == _TRAIN_STEPS
        assert all(window == observer.windows[0] for window in observer.windows)
        if policy == "default":
            torch.save([dict(window) for window in observer.windows], communication)
        else:
            compare_windows(torch.load(communication, weights_only=True), observer.windows, count)
        reference = torch.load(path, weights_only=True)
        torch.testing.assert_close(observer.rows[0], reference[0], atol=0, rtol=0)
        torch.testing.assert_close(observer.rows, reference)
    observer.report(case)
