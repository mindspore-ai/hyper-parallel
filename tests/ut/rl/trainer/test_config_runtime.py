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
"""CPU acceptance test for one complete successful Hyper-RL configuration."""
# Test fixtures inspect stable runtime config attributes and local registry state.
# pylint: disable=missing-public-docstring,protected-access

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import rl
import rl.config.validate as config_module
import torch
from rl.algorithm import build_algorithm
from rl.config.limits import resolve_vllm_automatic_limits
from rl.config.loader import load_config
from rl.config.resolve import build_runtime_config
from rl.config.schema import build_model_registration, uses_colocated_vllm
from rl.config.validate import validate_config
from rl.trainer.build import _TrainerBuilder
from rl.workers.engine.model import resolve_vllm_model

from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.trainer.config import normalize_distributed_setup_overrides


@pytest.fixture(name="validated_recipe")
def _validated_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Provide a valid baseline so each negative case isolates one configuration error."""
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: SimpleNamespace(type="npu"),
    )
    monkeypatch.setitem(config_module.ENVIRONMENTS._items, "ut-config-environment", lambda _context: object())
    config = resolve_vllm_automatic_limits(_complete_config(tmp_path))
    validate_config(config, build_algorithm(config["algorithm"]))
    return config


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("train", "max_steps"), 0, "max_steps must be positive"),
        (("train", "token_log_probs_mode"), "invalid", "token_log_probs_mode"),
        (("train", "token_log_probs_chunk_size"), 0, "token_log_probs_chunk_size"),
        (("train", "token_log_probs_chunk_size"), 513, "token_log_probs_chunk_size"),
        (("train", "old_log_prob_source"), "invalid", "old_log_prob_source"),
        (("train", "gradient_sync_each_micro_batch"), "true", "must be a boolean"),
        (("train", "accelerator", "reference_cpu_offload"), "false", "must be a boolean"),
        (("train", "accelerator", "offload_during_rollout"), "false", "must be a boolean"),
        (("train", "accelerator", "comm_fusion_zero_copy"), "false", "must be a boolean or null"),
        (("train", "optimizer", "no_decay_params"), "norm", "no_decay_params"),
        (("evaluation", "at_end"), "true", "at_end must be a boolean"),
        (("evaluation", "before_train"), "true", "before_train must be a boolean"),
        (("evaluation", "every_n_steps"), -1, "every_n_steps"),
        (("evaluation", "every_n_steps"), True, "every_n_steps"),
        (("train", "optimizer", "fp32_main_params"), "true", "must be a boolean"),
        (("train", "micro_batch_size"), 0, "micro_batch_size must be positive"),
        (("train", "balance_dp_tokens"), "true", "balance_dp_tokens"),
        (("train", "balance_dp_tokens"), True, "requires train.max_tokens_per_micro_batch"),
        (("train", "max_tokens_per_micro_batch"), 0, "max_tokens_per_micro_batch"),
        (("train", "old_log_prob_max_tokens_per_micro_batch"), True, "old_log_prob_max_tokens_per_micro_batch"),
        (("train", "reference_log_prob_max_tokens_per_micro_batch"), 0,
         "reference_log_prob_max_tokens_per_micro_batch"),
        (("train", "max_tokens_per_micro_batch"), True, "max_tokens_per_micro_batch"),
        (("train", "response_mini_batch_size"), 3, "cannot exceed the local rollout"),
        (("train", "policy_update_epochs"), 0, "policy_update_epochs must be positive"),
        (("rollout", "num_return_sequences"), 1, "at least 2"),
        (("rollout", "ignore_eos"), "false", "ignore_eos must be a boolean"),
        (("rollout", "collect_log_probs"), "false", "collect_log_probs must be a boolean"),
        (("rollout", "collect_log_probs"), False, "requires train.old_log_prob_source=actor"),
        (("rollout", "vllm", "seed"), -1, "seed must be a non-negative integer"),
        (("rollout", "vllm", "disable_log_stats"), "true", "disable_log_stats must be a boolean"),
        (("rollout", "vllm", "task_queue_enable"), 3, "task_queue_enable must be 1 or 2"),
        (("train", "accelerator", "cp"), 2, "invalid topology"),
        (("train", "accelerator", "pp"), 2, "invalid topology"),
        (("train", "accelerator", "tp"), 8, "invalid topology"),
        (("rollout", "vllm", "visible_devices"), "0", "disjoint from the trainer"),
        (("rollout", "vllm", "host"), "0.0.0.0", "loopback"),
        (("rollout", "vllm", "port"), True, "explicit integer"),
        (("rollout", "vllm", "dtype"), "float32", "requires bfloat16"),
        (("rollout", "vllm", "gpu_memory_utilization"), 1.0, "between 0 and 1"),
        (("rollout", "vllm", "request_concurrency"), 2, "replaced"),
        (("rollout", "vllm", "api_server_count"), 2, "controlled by vLLM upstream"),
        (("rollout", "vllm", "server_hccl_if_base_port"), 62000, "configured together"),
        (("evaluation", "max_samples"), 0, "max_samples must be positive"),
        (("evaluation", "ignore_eos"), 1, "ignore_eos must be a boolean"),
        (("train", "learning_gate", "max_step"), True, "positive integer or null"),
    ],
)
def test_config_rejects_invalid_runtime_contracts(
    validated_recipe: dict, path: tuple[str, ...], value: object, error: str,
) -> None:
    """Malformed production settings fail in validation before loading any model."""
    section = validated_recipe
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_fp32_main_parameter_policy_reaches_runtime_and_rejects_low_precision_reduction(validated_recipe) -> None:
    """The role optimizer and shared FSDP must receive one consistent main-gradient policy."""
    validated_recipe["train"]["optimizer"]["fp32_main_params"] = True
    validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))
    assert build_runtime_config(validated_recipe).optimizer.fp32_main_params
    validated_recipe["train"]["mixed_precision"]["reduce_dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="float32 gradient reduction"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_actor_anchor_can_disable_sampling_probabilities(validated_recipe) -> None:
    """The internal actor-anchor path can omit optional sampling evidence."""
    validated_recipe["train"]["old_log_prob_source"] = "actor"
    validated_recipe["rollout"]["collect_log_probs"] = False
    validated_recipe["rollout"]["seed"] = None
    validated_recipe["rollout"]["vllm"]["seed"] = 42
    validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))
    validated_recipe["consistency"] = {"enabled": True}
    with pytest.raises(ValueError, match="consistency requires schema_version=1"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_actor_critic_precision_policy_cannot_differ(validated_recipe) -> None:
    """Both models share the FSDP main-gradient policy and must own compatible optimizers."""
    validated_recipe["algorithm"]["name"] = "ppo"
    validated_recipe["train"]["optimizer"]["fp32_main_params"] = True
    validated_recipe["train"]["critic"] = {"optimizer": {"fp32_main_params": False}}
    with pytest.raises(ValueError, match="same fp32_main_params"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_config_accepts_optional_model_init_threads_and_rejects_boolean(validated_recipe: dict) -> None:
    """The optional thread setting preserves None and a positive integer without coercion."""
    algorithm = build_algorithm(validated_recipe["algorithm"])
    for threads in (None, 8):
        validated_recipe["train"]["model_init_cpu_threads"] = threads
        validate_config(validated_recipe, algorithm)
        actual = validated_recipe["train"]["model_init_cpu_threads"]
        assert actual == threads, f"Expected unchanged thread setting {threads!r}, got {actual!r}"
    validated_recipe["train"]["model_init_cpu_threads"] = True
    with pytest.raises(ValueError, match="model_init_cpu_threads.*positive integer"):
        validate_config(validated_recipe, algorithm)


def test_colocated_reward_model_config_rejects_conflicts(
    validated_recipe: dict, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check RM ownership, scoring callback and service ports before startup."""
    recipe = Path(rl.__file__).resolve().parent.parent / "examples/gsm8k/configs/qwen3_4b_gsm8k_model_reward.yaml"
    config = load_config(str(recipe), [])
    rollout = config["rollout"]["vllm"]
    world = rollout["tensor_parallel_size"] * rollout["data_parallel_size"]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", ",".join(map(str, range(world))))
    config["model"].update(validated_recipe["model"])
    config["reward_model"]["model_path"] = validated_recipe["model"]["weights_path"]
    for field in ("train_path", "test_path"):
        config["data"][field] = validated_recipe["data"][field]
    config = resolve_vllm_automatic_limits(config)
    validate_config(config, build_algorithm(config["algorithm"]))
    for field, value, error in (
        ("port", rollout["port"], "distinct"),
        ("scorer", "examples.gsm8k.agent:compute_gsm8k_reward", "async"),
        ("tensor_parallel_size", 3, "TP1/TP2"),
    ):
        old = config["reward_model"][field]
        config["reward_model"][field] = value
        with pytest.raises(ValueError, match=error):
            validate_config(config, build_algorithm(config["algorithm"]))
        config["reward_model"][field] = old


def _complete_config(tmp_path: Path) -> dict:
    """Build a complete configuration with real temporary model metadata."""
    model_dir = tmp_path / "model"
    tokenizer_dir = tmp_path / "tokenizer"
    model_dir.mkdir()
    tokenizer_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "tie_word_embeddings": True,
                "hidden_size": 8,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "head_dim": 4,
                "layer_types": ["full_attention", "full_attention"],
            }
        ),
        encoding="utf-8",
    )
    train_path = tmp_path / "train.parquet"
    test_path = tmp_path / "test.parquet"
    train_path.touch()
    test_path.touch()
    return {
        'model': {
            'name': 'qwen3',
            'registry_name': 'qwen',
            'weights_path': str(model_dir),
            'tokenizer_path': str(tokenizer_dir),
            'attn_implementation': 'sdpa',
        },
        'data': {
            'train_path': str(train_path),
            'test_path': str(test_path),
            'max_prompt_length': 16,
        },
        'rollout': {
            'engine': 'vllm',
            'num_return_sequences': 2,
            'max_new_tokens': 8,
            'seed': 7,
            'ignore_eos': False,
            'vllm': {
                'deployment': 'disjoint',
                'data_parallel_size': 1,
                'tensor_parallel_size': 1,
                'visible_devices': '4',
                'host': '127.0.0.1',
                'port': 8200,
                'dtype': 'bfloat16',
                'gpu_memory_utilization': 0.8,
                'kv_cache_memory_bytes': 2 * 1024 * 1024,
                'max_model_len': 64,
                'max_num_seqs': None,
                'max_num_batched_tokens': 64,
                'block_size': 16,
                'model_implementation': 'native',
                'weight_sync': {
                    'strategy': 'full_gather',
                    'bucket_size_mb': 1,
                },
            },
        },
        'agentic': {
            'environment': 'ut-config-environment',
            'max_turns': 1,
            'max_observation_tokens': 0,
            'interaction_mode': 'single_turn',
            'apply_chat_template': False,
        },
        'algorithm': {
            'name': 'grpo',
            'loss_aggregation': 'token-mean',
        },
        'evaluation': {
            'enabled': True,
            'batch_size': 1,
            'max_new_tokens': 8,
            'max_samples': 2,
            'log_samples': 0,
            'progress_steps': 0,
            'ignore_eos': False,
        },
        'train': _training_config(tmp_path),
        'logging': {
            'backends': ['console'],
            'wandb': {
                'mode': 'disabled',
            },
        },
    }


def test_complete_config_resolves_validates_and_builds_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One real disjoint Qwen3 recipe reaches validated HyperAutoModel runtime objects."""
    config = _complete_config(tmp_path)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: SimpleNamespace(type="npu"),
    )
    monkeypatch.setitem(
        config_module.ENVIRONMENTS._items,
        "ut-config-environment",
        lambda _context: object(),
    )

    resolved = resolve_vllm_automatic_limits(config)
    algorithm = build_algorithm(resolved["algorithm"])
    validate_config(resolved, algorithm)
    registration = build_model_registration(resolved)
    runtime = build_runtime_config(resolved)

    assert config["rollout"]["vllm"]["max_num_seqs"] is None
    assert resolved["rollout"]["vllm"]["max_num_seqs"] == 2
    assert not uses_colocated_vllm(resolved)
    assert registration.name == "qwen"
    assert registration.family == "qwen3"
    assert registration.tie_word_embeddings
    assert runtime.training.train_iters == 2
    assert runtime.training.global_batch_size == 1
    assert runtime.training.backend == "hccl"
    assert runtime.accelerator.tp_size == 1
    assert runtime.fsdp_config.dp_shard_size == 1
    assert runtime.fsdp_config.mix_precision.param_dtype == "bfloat16"
    assert runtime.fsdp_config.mix_precision.reduce_dtype == "float32"
    assert runtime.activation_checkpoint.mode == "selective"
    assert runtime.activation_checkpoint.selective.recompute_regions[0].module_path == "self_attn"
    assert runtime.activation_checkpoint.selective.recompute_regions[0].layers == (0, 1)
    assert runtime.checkpoint.save_ckpt
    assert runtime.model.to_dict()["_target_"] == "rl.workers.adapters.qwen3.build_causal_lm"
    assert runtime.model.torch_dtype == "bfloat16"
    assert runtime.optimizer.target.to_dict()["_target_"] == "hyper_parallel.components.optim.AdamW"


@pytest.mark.parametrize(
    ("configured", "expected_mode"),
    [(False, "off"), (True, "full"), ("off", "off"), ("full", "full")],
)
def test_activation_checkpoint_scalar_shorthand_resolves_to_typed_config(
    validated_recipe: dict, configured: object, expected_mode: str,
) -> None:
    """Legacy RL scalar shorthand should normalize before reaching model construction."""
    validated_recipe["train"]["accelerator"]["activation_checkpoint"] = configured

    runtime = build_runtime_config(validated_recipe)

    assert runtime.activation_checkpoint.mode == expected_mode
    assert runtime.activation_checkpoint.to_dict() == {"mode": expected_mode}


def test_activation_checkpoint_replacement_schema_preserves_swap_config(validated_recipe: dict) -> None:
    """Structured hybrid configuration should retain exact recompute and swap targets."""
    validated_recipe["train"]["accelerator"]["activation_checkpoint"] = {
        "mode": "hybrid",
        "full": {
            "recompute_layer": [0],
            "exclude_region": {
                "swap": {
                    "group_swap": False,
                    "cpu_pool": 512,
                    "self_attn": [0],
                },
            },
        },
        "selective": {
            "recompute": {"mlp": [1]},
            "swap": {
                "group_swap": True,
                "cpu_pool": 256,
                "self_attn": [1],
            },
        },
    }

    runtime = build_runtime_config(validated_recipe)

    checkpoint = runtime.activation_checkpoint
    assert checkpoint.mode == "hybrid"
    assert checkpoint.full.recompute_layers == (0,)
    assert checkpoint.full.swap_regions[0].module_path == "self_attn"
    assert checkpoint.full.cpu_pool_mb == 512
    assert not checkpoint.full.group_swap
    assert checkpoint.selective.recompute_regions[0].module_path == "mlp"
    assert checkpoint.selective.swap_regions[0].layers == (1,)
    assert checkpoint.selective.cpu_pool_mb == 256
    assert checkpoint.selective.group_swap


def test_activation_checkpoint_rejects_legacy_selective_without_targets(validated_recipe: dict) -> None:
    """Selective mode should fail validation before distributed model startup without exact targets."""
    validated_recipe["train"]["accelerator"]["activation_checkpoint"] = "selective"

    with pytest.raises(ValueError, match="requires activation_checkpoint.selective"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [("deepseek_v3", "DeepseekV3ForCausalLM")],
)
def test_removed_model_families_fail_before_runtime_construction(
    tmp_path: Path, model_type: str, architecture: str,
) -> None:
    """A Qwen3 label cannot bypass checkpoint identity validation."""
    config = _complete_config(tmp_path)
    config_path = Path(config["model"]["weights_path"]) / "config.json"
    config_path.write_text(json.dumps({"model_type": model_type, "architectures": [architecture]}))
    with pytest.raises(ValueError, match="Unsupported RL model identity"):
        build_model_registration(config)


@pytest.mark.parametrize("ep", [0, 2, 4, True, "1"])
def test_dense_runtime_rejects_expert_parallelism(tmp_path: Path, ep: object) -> None:
    """Runtime construction rejects stale EP settings even without full validation."""
    config = _complete_config(tmp_path)
    config["train"]["accelerator"]["ep"] = ep
    with pytest.raises(ValueError, match="train.accelerator.ep=1"):
        build_runtime_config(config)


@pytest.mark.parametrize("option", ["enable_expert_parallel", "enable_eplb"])
def test_dense_rollout_rejects_expert_options(option: str) -> None:
    """Removed expert options fail rather than silently starting dense rollout."""
    with pytest.raises(ValueError, match=option):
        config_module._validate_dense_parallelism({option: True}, {})


@pytest.mark.parametrize("implementation", ["native"])
def test_dense_registration_preserves_both_rollout_implementations(
    tmp_path: Path, implementation: str,
) -> None:
    """Checkpoint identity resolves both supported dense rollout paths."""
    registration = build_model_registration(_complete_config(tmp_path))
    rollout = resolve_vllm_model(registration, implementation)
    assert rollout.family == "qwen3"
    assert rollout.architecture == (
        "Qwen3ForCausalLM" if implementation == "hyper" else "Qwen3ForCausalLM"
    )
    config_module._validate_dense_parallelism(
        {"enable_expert_parallel": False, "enable_eplb": False}, {"ep": 1},
    )


@pytest.fixture(name="validation_config")
def fixture_validation_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Provide a valid recipe with mocked accelerator and environment registration."""
    config = _complete_config(tmp_path)
    config["rollout"]["vllm"]["max_num_seqs"] = 2
    config["train"]["accelerator"]["dp_shard"] = 2
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: SimpleNamespace(type="npu"),
    )
    monkeypatch.setitem(config_module.ENVIRONMENTS._items, "ut-config-environment", lambda _context: object())
    return config


@pytest.mark.parametrize("deployment", ["colocated", "disjoint"])
@pytest.mark.parametrize("trainer_tp", [1, 2])
@pytest.mark.parametrize("rollout_tp", [1, 2])
@pytest.mark.parametrize("strategy", ["full_gather"])
def test_supported_parallel_and_weight_sync_combinations(
    validation_config: dict, deployment: str, trainer_tp: int, rollout_tp: int, strategy: str,
) -> None:
    """Both deployments retain supported trainer/rollout TP and weight-sync combinations."""
    config = validation_config
    accelerator = config["train"]["accelerator"]
    accelerator.update(tp=trainer_tp, cpu_offload=True)
    world_size = 2 * trainer_tp
    vllm = config["rollout"]["vllm"]
    vllm.update(deployment=deployment, data_parallel_size=world_size // rollout_tp,
                tensor_parallel_size=rollout_tp)
    vllm["weight_sync"]["strategy"] = strategy
    if deployment == "colocated":
        vllm.pop("visible_devices")
    else:
        vllm["visible_devices"] = ",".join(str(device) for device in range(4, 4 + world_size))
    validate_config(config, build_algorithm(config["algorithm"]))


@pytest.mark.parametrize("field", ["data_parallel_size", "tensor_parallel_size"])
@pytest.mark.parametrize("value", [0, -1, True, "2", 1.5, None])
def test_rollout_parallel_sizes_still_require_positive_integers(
    validation_config: dict, field: str, value: object,
) -> None:
    """Unified integer validation rejects zero, negative, Boolean and noninteger sizes."""
    validation_config["rollout"]["vllm"][field] = value
    with pytest.raises(ValueError, match=field):
        validate_config(validation_config, build_algorithm(validation_config["algorithm"]))


@pytest.mark.parametrize("field,value", [("tp", 3), ("cp", 2), ("pp", 2), ("dp_replicate", 2)])
@pytest.mark.parametrize("engine", ["vllm", "custom"])
def test_training_topology_is_checked_for_all_engines(
    validation_config: dict, monkeypatch: pytest.MonkeyPatch, field: str, value: int, engine: str,
) -> None:
    """Removing weight-sync duplicate checks must not admit unsupported training axes."""
    validation_config["train"]["accelerator"][field] = value
    validation_config["rollout"]["engine"] = engine
    monkeypatch.setattr(config_module, "ROLLOUT_ENGINES", SimpleNamespace(names=(engine,)))
    with pytest.raises(ValueError, match="invalid topology"):
        validate_config(validation_config, build_algorithm(validation_config["algorithm"]))


@pytest.mark.parametrize("rollout_tp", [3, 4])
def test_colocated_device_product_rejects_invalid_tp(validation_config: dict, rollout_tp: int) -> None:
    """The device-product check also rejects nondivisible or oversized rollout TP."""
    validation_config["train"]["accelerator"]["cpu_offload"] = True
    vllm = validation_config["rollout"]["vllm"]
    vllm.update(deployment="colocated", tensor_parallel_size=rollout_tp)
    vllm.pop("visible_devices")
    with pytest.raises(ValueError, match="devices must match"):
        validate_config(validation_config, build_algorithm(validation_config["algorithm"]))


@pytest.mark.parametrize("field,value", [("strategy", "invalid"), ("bucket_size_mb", 0)])
def test_weight_sync_boundary_still_rejects_invalid_options(
    validation_config: dict, field: str, value: object,
) -> None:
    """Weight-sync's canonical resolver remains authoritative for option validation."""
    validation_config["rollout"]["vllm"]["weight_sync"][field] = value
    with pytest.raises(ValueError, match="strategy|bucket_size_mb"):
        validate_config(validation_config, build_algorithm(validation_config["algorithm"]))


def test_model_resolution_still_rejects_invalid_implementation(validation_config: dict) -> None:
    """Model resolution retains the implementation check removed from capacity validation."""
    validation_config["rollout"]["vllm"]["model_implementation"] = "invalid"
    with pytest.raises(ValueError, match="model_implementation"):
        validate_config(validation_config, build_algorithm(validation_config["algorithm"]))


def _training_config(tmp_path):
    """Return fresh optimizer, precision and checkpoint settings for configuration tests."""
    return {"plan_overrides": [],
        "max_steps": 2,
        "prompt_batch_size": 1,
        "micro_batch_size": 1,
        "response_mini_batch_size": 2,
        "policy_update_epochs": 1,
        "seed": 1234,
        "comm_backend": "hccl",
        "init_device": "meta",
        "learning_gate": {"enabled": False},
        "accelerator": {
            "dp_replicate": 1,
            "dp_shard": 1,
            "tp": 1,
            "cp": 1,
            "pp": 1,
            "cpu_offload": False,
            "reshard_after_forward": True,
            "comm_fusion": True,
            "activation_checkpoint": {
                "mode": "selective",
                "selective": {"recompute": {"self_attn": [0, 1]}},
            },
        },
        "optimizer": {
            "lr": 1.0e-6,
            "weight_decay": 0.01,
            "betas": [0.9, 0.95],
            "eps": 1.0e-8,
            "foreach": False,
            "max_grad_norm": 1.0,
            "lr_decay_style": "constant",
            "lr_warmup_ratio": 0.1,
            "lr_min": 0.0,
        },
        "mixed_precision": {
            "enabled": True,
            "param_dtype": "bf16",
            "reduce_dtype": "fp32",
            "output_dtype": None,
        },
        "checkpoint": {
            "output_dir": str(tmp_path / "checkpoints"),
            "save_steps": 0,
            "save_final": True,
            "verify_reload": False,
        },
    }


@pytest.mark.parametrize("actor_offload,reference_offload", [(True, False), (False, True), (False, False)])
def test_role_offload_reuses_shared_fsdp_config(validated_recipe, actor_offload, reference_offload):
    """Reference overrides must not mutate Actor residency or the caller configuration."""
    accelerator = validated_recipe["train"]["accelerator"]
    accelerator.update(cpu_offload=actor_offload, reference_cpu_offload=reference_offload, comm_fusion_zero_copy=True)
    validated_recipe["train"]["max_tokens_per_micro_batch"] = 3000
    validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))
    actor = build_runtime_config(validated_recipe)
    reference = build_runtime_config(validated_recipe, reference=True)
    assert actor.fsdp_config.enable_offload is actor_offload
    assert actor.fsdp_config.comm_fusion_zero_copy is True
    assert reference.fsdp_config.enable_offload is reference_offload
    assert accelerator["cpu_offload"] is actor_offload
    if actor_offload or reference_offload:
        assert "cpu:gloo" in actor.training.backend
    with pytest.raises(ValueError, match="both Critic and Reference"):
        build_runtime_config(validated_recipe, critic=True, reference=True)


def test_dynamic_actor_rejects_unvalidated_tensor_parallel_scope(validated_recipe: dict) -> None:
    """The first dynamic Actor integration has an explicit dense TP1 boundary."""
    validated_recipe["train"]["max_tokens_per_micro_batch"] = 3000
    validated_recipe["train"]["accelerator"]["tp"] = 2
    with pytest.raises(ValueError, match="Dynamic Actor batching requires"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


@pytest.mark.parametrize("tp", [1, 2])
def test_dense_phase_offload_with_independent_reference(validation_config, tmp_path, tp):
    """The training shards can stay on device for updates at either TP width."""
    accelerator = validation_config["train"]["accelerator"]
    accelerator["tp"] = tp
    accelerator.pop("cpu_offload", None)
    rollout = validation_config["rollout"]["vllm"]
    rollout.update(deployment="colocated", tensor_parallel_size=tp, data_parallel_size=2)
    rollout.pop("visible_devices", None)
    path = tmp_path / "recipe.yaml"
    path.write_text(json.dumps(validation_config), encoding="utf-8")
    config = load_config(str(path), ["--train.accelerator.cpu_offload=false",
                                     "--train.accelerator.reference_cpu_offload=true",
                                     "--train.accelerator.offload_during_rollout=true"])
    validate_config(config, build_algorithm(config["algorithm"]))
    assert not build_runtime_config(config).fsdp_config.enable_offload
    assert build_runtime_config(config, reference=True).fsdp_config.enable_offload


@pytest.mark.parametrize("training_offload", [False, True])
def test_rollout_offload_keeps_training_offload_independent(validation_config, training_offload):
    """Stage residency does not rewrite the selected training CPU policy."""
    accelerator = validation_config["train"]["accelerator"]
    accelerator.update(offload_during_rollout=True, cpu_offload=training_offload, tp=1)
    validation_config["rollout"]["vllm"].update(deployment="colocated", tensor_parallel_size=1, data_parallel_size=2)
    validation_config["rollout"]["vllm"].pop("visible_devices", None)
    validate_config(validation_config, build_algorithm(validation_config["algorithm"]))
    assert accelerator["cpu_offload"] is training_offload


def test_rollout_offload_rejects_disjoint_inference(validated_recipe):
    """Stage offload runs at the shared training and rollout device boundary."""
    validated_recipe["train"]["accelerator"]["offload_during_rollout"] = True
    validated_recipe["rollout"]["vllm"]["deployment"] = "disjoint"
    with pytest.raises(ValueError, match="offload_during_rollout requires"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_selected_token_probabilities_validate_supported_scope(validated_recipe: dict) -> None:
    """The opt-in adapter preserves default behavior and rejects unsupported algorithms."""
    config = validated_recipe
    config["train"]["token_log_probs_mode"] = "selected_chunked"
    validate_config(config, build_algorithm(config["algorithm"]))
    with pytest.raises(ValueError, match="selected_chunked requires"):
        config_module._validate_token_log_probs(
            config, config_module.build_model_registration(config), SimpleNamespace(name="ppo"),
        )
    config["train"]["accelerator"]["tp"] = 2
    with pytest.raises(ValueError, match="selected_chunked requires"):
        config_module._validate_token_log_probs(config, config_module.build_model_registration(config),
                                              build_algorithm(config["algorithm"]))


@pytest.mark.parametrize("rules", [None, {}, "implicit"])
def test_config_requires_explicit_plan_rules(validated_recipe, rules):
    """Reject implicit or malformed training replacement declarations."""
    if rules is None:
        validated_recipe["train"].pop("plan_overrides")
    else:
        validated_recipe["train"]["plan_overrides"] = rules
    with pytest.raises(ValueError, match="plan_overrides"):
        validate_config(validated_recipe, build_algorithm(validated_recipe["algorithm"]))


def test_role_rules_replace_shared_list_without_mutating_actor(validated_recipe):
    """Normalization of one role cannot overwrite another role's declarations."""

    train = validated_recipe["train"]
    train["plan_overrides"] = [{"match": "*.mlp", "region_dispatch": True}]
    train["reference"] = {"plan_overrides": []}
    train["critic"] = {"plan_overrides": []}
    actor = build_runtime_config(validated_recipe)
    reference = build_runtime_config(validated_recipe, reference=True)
    critic = build_runtime_config(validated_recipe, critic=True)
    setup = DistributedSetup()
    normalize_distributed_setup_overrides(setup, actor)
    before = setup.plan_overrides
    reference_setup = replace(setup)
    normalize_distributed_setup_overrides(reference_setup, reference)
    assert len(actor.plan_overrides) == 1
    assert reference.plan_overrides == critic.plan_overrides == []
    assert setup.plan_overrides is before
    assert reference_setup.plan_overrides is None
    assert train["plan_overrides"] == [{"match": "*.mlp", "region_dispatch": True}]


def test_effective_role_config_keeps_declared_and_active_rules(validated_recipe):
    """Persist declared HP fields separately from condition-filtered selections."""

    runtime = build_runtime_config(validated_recipe)
    setup = DistributedSetup()
    normalize_distributed_setup_overrides(setup, runtime)
    builder = object.__new__(_TrainerBuilder)
    builder.resolved_config = validated_recipe
    builder._record_role_config("actor", runtime, setup)
    effective = validated_recipe["effective_training"]["actor"]
    assert effective["source"] == "train.plan_overrides"
    assert effective["runtime"] == runtime.to_dict()
    assert effective["active_module_matches"] == []
