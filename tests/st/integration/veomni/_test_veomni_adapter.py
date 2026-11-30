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
"""HyperParallel assertions and workers for the VeOmni integration tests."""

import gc
import json
import os
import sys
from importlib import import_module
from math import isfinite
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.distributed as dist
import yaml
from datasets import Dataset
from transformers import Qwen3Config
from veomni.arguments import AcceleratorConfig, FSDPConfig, ModelArguments, OptimizerConfig, parse_args
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.dummy_dataset import build_dummy_dataset
from veomni.models import build_foundation_model
from veomni.trainer.text_trainer import TextTrainer, VeOmniArguments
from veomni.utils.device import get_device_type, get_torch_device

from hyper_parallel import HSDPModule
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.integration.veomni import apply_hyper_parallel_patch, remove_hyper_parallel_patch
from tests.common.distributed_launcher import torchrun_case


_NUM_PROCESSES = 2
_SEQUENCE_LENGTH = 64
_METRICS = ("loss", "grad_norm")
_TRAINING_CONFIG_ENV = "HYPER_PARALLEL_VEOMNI_TRAINING_CONFIG"


def check_patch_bindings() -> None:
    """Verify that the real adapter patches and restores VeOmni's entry points."""
    dependencies = {
        "veomni.trainer.vlm_trainer": ("_get_vlm_visual_module",),
        "veomni.optim.optimizer": (
            "_collect_muon_kwargs", "_make_param_groups_for_subset",
            "_should_build_extra_parallel_aware", "_is_extra_parallel_param",
        ),
        "veomni.distributed.torch_parallelize": ("sort_fqn_by_submodule_first",),
        "veomni.lora.state_dict": ("strip_adapter_name",),
        "veomni.utils.dtensor_utils": ("rewrap_dtensor_local",),
    }
    for module_name, names in dependencies.items():
        module = import_module(module_name)
        for name in names:
            dependency = getattr(module, name, None)
            assert callable(dependency), f"{module_name}.{name}={dependency!r}, expected a callable"

    targets = {
        "veomni.models.checkpoint.weights": ("_dispatch_parameter", "_find_submodule"),
        "veomni.distributed.fsdp2.clip_grad_norm": ("clip_grad_norm",),
        "veomni.optim.optimizer": ("build_optimizer",),
        "veomni.checkpoint.dcp_checkpointer": ("OptimizerState", "get_model_state_dict", "set_model_state_dict"),
        "veomni.distributed.torch_parallelize": ("fully_shard", "FSDPModule", "parallelize_model_fsdp2"),
        "veomni.lora.state_dict": ("get_lora_state_dict",),
        "veomni.models.checkpoint.convert": ("export_weights",),
        "veomni.distributed.emb_parallel.sharded_embedding": ("register_fsdp_forward_method",),
    }
    originals = []
    for module_name, names in targets.items():
        module = import_module(module_name)
        originals.extend((module, name, getattr(module, name)) for name in names)

    args = ModelArguments(
        model_path="unused",
        accelerator=AcceleratorConfig(fsdp_config=FSDPConfig(fsdp_mode="hyper_fsdp2")),
        optimizer=OptimizerConfig(type="hyper_muon"),
    )
    try:
        apply_hyper_parallel_patch(args)
        for module, name, original in originals:
            actual = getattr(module, name)
            assert actual is not original, f"{module.__name__}.{name} remained {actual!r}, expected a replacement"
    finally:
        remove_hyper_parallel_patch()
    for module, name, original in originals:
        actual = getattr(module, name)
        assert actual is original, f"{module.__name__}.{name}={actual!r}, expected the original {original!r}"


def _read_tokens(example: dict[str, Any], **_kwargs: Any) -> list[dict[str, torch.Tensor]]:
    """Read pretokenized synthetic samples through the VeOmni data pipeline."""
    return [{name: torch.tensor(values) for name, values in example.items()}]


class _ObservedTextTrainer(TextTrainer):
    """Record training metrics while the real VeOmni text trainer runs."""

    def __init__(self, args: VeOmniArguments) -> None:
        super().__init__(args)
        self.metrics = {name: [] for name in _METRICS}
        if args.model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2":
            model = self.base.model.model
            assert isinstance(model, HSDPModule), f"Wrapped model type={type(model)}, expected {HSDPModule}"
        if args.model.optimizer.type == "hyper_muon":
            optimizer = self.base.model.optimizer.optimizers_dict["muon"]
            assert isinstance(optimizer, Muon), f"Muon optimizer type={type(optimizer)}, expected {Muon}"

    # VeOmni normally tokenizes raw examples here. The fixture contains tokens and labels.
    def _build_data_transform(self) -> None:
        self.base.data_transform = _read_tokens

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None) -> None:
        """Record the same data-parallel mean loss and running gradient norm as upstream."""
        super().on_step_end(loss=loss, loss_dict=loss_dict, grad_norm=grad_norm, aux_metrics=aux_metrics)
        state = self.base.model.parallel_state
        loss_tensor = torch.tensor([float(loss)], dtype=torch.float32, device=self.base.device)
        dist.all_reduce(loss_tensor, group=state.dp_group)
        self.metrics["loss"].append(loss_tensor.item() / state.dp_size)
        self.metrics["grad_norm"].append(float(grad_norm))

    def on_train_end(self) -> None:
        """Write the completed run's metrics from rank zero."""
        super().on_train_end()
        train = self.base.args.train
        if train.global_rank == 0:
            output = Path(train.checkpoint.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            (output / "log_dict.json").write_text(json.dumps(self.metrics, indent=4), encoding="utf-8")


def test_train_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the VeOmni trainer in each worker started by HyperParallel's torchrun helper."""
    config = os.environ[_TRAINING_CONFIG_ENV]
    monkeypatch.setattr(sys, "argv", [__file__, config])
    _ObservedTextTrainer(parse_args(VeOmniArguments)).train()


def _write_model(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Save deterministic Qwen3 weights using the same small model geometry as VeOmni."""
    config = Qwen3Config.from_dict({
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": 4096,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 40960,
        "rope_theta": 1_000_000,
        "bos_token_id": 4094,
        "eos_token_id": 4095,
        "tie_word_embeddings": False,
        "use_cache": True,
        "dtype": "bfloat16",
        "max_window_layers": 2,
    })
    config.save_pretrained(root / "model_config")
    device = get_torch_device()
    with monkeypatch.context() as patch, torch.random.fork_rng(devices=[device.current_device()], device_type="npu"):
        patch.setenv("MODELING_BACKEND", "hf")
        torch.random.default_generator.manual_seed(42)
        device.manual_seed(42)
        model = build_foundation_model(
            config_path=str(root / "model_config"), weights_path=None, torch_dtype="float32", init_device="npu",
            ops_implementation=OpsImplementationConfig(attn_implementation="eager"),
        )
        model.save_pretrained(root / "model", save_original_format=True)
    del model
    gc.collect()
    device.empty_cache()


def _write_dataset(root: Path, samples: int) -> None:
    """Generate two deterministic Parquet shards with the VeOmni text fixture."""
    directory = root / "data"
    directory.mkdir()
    examples = build_dummy_dataset("text", samples, _SEQUENCE_LENGTH)
    shard_size = samples // 2
    for shard, start in enumerate(range(0, samples, shard_size)):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(start)
            rows = [examples[index][0] for index in range(start, start + shard_size)]
        Dataset.from_list(rows).to_parquet(directory / f"{shard}.parquet")


def _run_training(
    root: Path, monkeypatch: pytest.MonkeyPatch, name: str, *,
    fsdp_mode: str = "hyper_fsdp2", optimizer: str = "adamw", steps: int = 2,
    save_steps: int = 0, load_path: Optional[Path] = None,
) -> dict[str, list[float]]:
    """Run two-NPU training and return the recorded loss and gradient norms."""
    output = root / name
    output.mkdir()
    config = {
        "model": {
            "model_path": str(root / "model"),
            "config_path": str(root / "model_config"),
            "accelerator": {
                "init_device": "meta", "fsdp_config": {"fsdp_mode": fsdp_mode}, "ulysses_size": 1, "ep_size": 1,
            },
            "optimizer": {"type": optimizer, "muon_ns_implementation": "std"},
            "ops_implementation": {
                "attn_implementation": "flash_attention_2",
                "moe_implementation": "fused_npu",
                "cross_entropy_loss_implementation": "chunk_loss",
                "rms_norm_implementation": "torch_npu",
                "rotary_pos_emb_implementation": "torch_npu",
                "rotary_pos_emb_vision_implementation": "torch_npu",
                "gated_mlp_implementation": "eager",
                "load_balancing_loss_implementation": "eager",
                "rms_norm_gated_implementation": "torch_npu",
                "causal_conv1d_implementation": "triton",
                "chunk_gated_delta_rule_implementation": "triton",
            },
        },
        "data": {
            "train_path": str(root / "data"), "max_seq_len": _SEQUENCE_LENGTH, "dyn_bsz_buffer_size": 1,
            "dataloader": {"shuffle": optimizer != "adamw"},
        },
        "train": {
            "global_batch_size": 8, "micro_batch_size": 1, "bsz_warmup_ratio": 0, "num_train_epochs": 1,
            "enable_full_determinism": True, "enable_batch_invariant_mode": True, "max_steps": steps,
            "checkpoint": {
                "output_dir": str(output), "save_epochs": 0, "save_steps": save_steps,
                "save_hf_weights": False, "load_path": str(load_path) if load_path is not None else None,
            },
        },
    }
    config_path = output / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setenv(_TRAINING_CONFIG_ENV, str(config_path))
        patch.setenv("MODELING_BACKEND", "veomni")
        patch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[4]), prepend=os.pathsep)
        patch.chdir(output)
        torchrun_case(__file__, "test_train_text", num_proc=_NUM_PROCESSES)
    metrics = output / "log_dict.json"
    assert metrics.is_file(), f"VeOmni training run {name} did not produce metrics at {metrics}"
    return json.loads(metrics.read_text(encoding="utf-8"))


def _prepare_training(root: Path, monkeypatch: pytest.MonkeyPatch, samples: int) -> None:
    device = get_torch_device()
    cpu_only = os.environ.get("HYPER_PARALLEL_TEST_DEVICE_TYPE", "").strip().lower() == "cpu"
    if cpu_only or get_device_type() != "npu" or not device.is_available() or device.device_count() < _NUM_PROCESSES:
        pytest.skip("Requires two Ascend NPU devices.")
    _write_model(root, monkeypatch)
    _write_dataset(root, samples)


def _check_metrics(metrics: dict[str, list[float]], steps: int) -> None:
    for name in _METRICS:
        values = metrics[name]
        assert len(values) == steps, f"{name}={values}, expected {steps} training steps"
        assert all(isfinite(value) for value in values), f"{name}={values}, expected all finite values"


def check_fsdp_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check native FSDP2 parity and resume from the first HyperParallel checkpoint."""
    _prepare_training(tmp_path, monkeypatch, samples=24)
    hyper = _run_training(tmp_path, monkeypatch, "adamw", steps=3, save_steps=1)
    _check_metrics(hyper, steps=3)
    native = _run_training(tmp_path, monkeypatch, "torch_adamw", fsdp_mode="fsdp2", steps=3)
    _check_metrics(native, steps=3)
    for name in _METRICS:
        assert hyper[name] == pytest.approx(native[name], rel=1e-5, abs=1e-6), (
            f"{name}: Hyper FSDP2={hyper[name]}, expected native FSDP2={native[name]}"
        )

    checkpoint = tmp_path / "adamw" / "checkpoints" / "global_step_1"
    resumed = _run_training(tmp_path, monkeypatch, "adamw_resumed", steps=3, load_path=checkpoint)
    _check_metrics(resumed, steps=2)
    for name in _METRICS:
        expected = hyper[name][1:]
        assert resumed[name] == pytest.approx(expected, rel=1e-5, abs=1e-6), (
            f"{name}: resumed={resumed[name]}, expected uninterrupted={expected}"
        )


def check_muon_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check optimizer selection and finite metrics over two Hyper Muon steps."""
    _prepare_training(tmp_path, monkeypatch, samples=16)
    metrics = _run_training(tmp_path, monkeypatch, "hyper_muon", optimizer="hyper_muon")
    _check_metrics(metrics, steps=2)
