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
from importlib.resources import files
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.text_trainer import TextTrainer


_TRAIN_STEPS = 2
_SEQUENCE_LENGTH = 64
_VOCAB_SIZE = 128
_RECIPE = "examples/dsv41_graph/train_demo_graph_muon.yaml"


def _write_model_assets(directory: Path) -> None:
    """Create a reduced-width V4.1 config with SWA, compressed source, and reuse layers."""
    text_config = {
        "vocab_size": _VOCAB_SIZE,
        "hidden_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "qk_rope_head_dim": 32,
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
        "rope_scaling": None,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 8,
        "compress_ratios": [0, 0, 2, 2],
        "compress_rope_theta": 160000.0,
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 8,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 2,
        "hc_eps": 1.0e-6,
        "engram_layer_ids": [1],
        "engram_head_dim": 8,
    }
    config = {
        "model_type": "deepseek_v41",
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "image_token_id": 3,
        "text_config": text_config,
        # The validation builder reads release metadata even for a text-only crop.
        "vision_config": {
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "downsample_ratio": 3,
            "max_image_tokens": 64,
            "min_pixels": 196,
            "max_wh_ratio": None,
        },
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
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


def _build_config(directory: Path) -> TrainerConfig:
    """Keep the example topology and feature settings while bounding CI work."""
    _write_model_assets(directory)
    data_path = _write_packing_inputs(directory)
    recipe = files("hyper_parallel.compile").joinpath(*_RECIPE.split("/"))
    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    # FP32 states need the Torch formula; OpSelect does not filter backends by dtype.
    config.setdefault("ops", {})["mhc_post"] = "native"
    config["model_init_dtype"] = "float32"
    config["model"].update(
        config_path=str(directory),
        engram_assets_path=str(directory / "engram.json"),
        num_routed_experts=8,
        torch_dtype="float32",
        # The optional router loss uses a c10d count reduction without a Torch 2.10 fake kernel.
        moe_aux_loss_coeff=0.0,
    )
    config["training"]["max_steps"] = _TRAIN_STEPS
    config["dataset"]["data_path"] = str(data_path)
    config["dataset"]["model_assets"]["tokenizer"]["pretrained_model_name_or_path"] = str(directory)
    config["dataset"]["data_config"].update(max_seq_len=_SEQUENCE_LENGTH, cache_dir=str(directory / "cache"))
    config["dataloader"]["min_buffered_samples"] = 8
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


def test_deepseek_v41_graph_training(tmp_path: Path) -> None:
    """Run two optimizer steps from packed text with the actual V4.1 model."""
    trainer = TextTrainer(_build_config(tmp_path))
    packing = _TrainingObserver(trainer.base)
    trainer.base._callbacks.append(packing)  # pylint: disable=protected-access
    trainer.train()

    model = trainer.base.model
    assert isinstance(model, DeepseekV41ForCausalLM), f"Expected DeepSeek-V4.1, got {type(model).__name__}"
    step = trainer.base.state.global_step
    assert step == _TRAIN_STEPS, f"Expected {_TRAIN_STEPS} optimizer steps, got {step}"
    expected_batches = _TRAIN_STEPS * trainer.base.num_micro_batches
    assert packing.checked_batches == expected_batches, (
        f"Checked {packing.checked_batches} of {expected_batches} batches"
    )
