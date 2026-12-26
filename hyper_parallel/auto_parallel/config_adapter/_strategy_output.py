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
"""Strategy output writer for auto parallel strategy search.

Serializes :class:`NormalizedConfig` instances to JSON or YAML files,
generates human-readable summaries, and provides a PPB (PR524)
configuration stub.
"""

import json
import logging
import os
from typing import Any, Dict, Optional, Sequence

import yaml  # type: ignore[import-untyped]

from hyper_parallel.auto_parallel._hf_model_spec import is_auto_models_schema
from hyper_parallel.auto_parallel.config_adapter._normalized_config import CHOSEN_RECOMPUTE, NormalizedConfig


logger = logging.getLogger(__name__)


def _resolve_pp_degree(pp_cfg: Dict) -> int:
    """Resolve pp_degree to a scalar from pp_config."""
    pp_degree_val = pp_cfg.get("pp_degree", 1)
    if isinstance(pp_degree_val, list):
        return pp_degree_val[0] if pp_degree_val else 1
    return pp_degree_val


def _write_json(data: Dict[str, Any], output_path: str) -> None:
    """Write a dict as a pretty-printed JSON file."""
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
        fh.write("\n")


# Mapping from resolved strategy keys to HP YAML accelerator field names.
_YAML_KEY_MAP: Dict[str, str] = {
    "dp_shard": "dp_shard",
    "dp_replicate": "dp_replicate",
    "data_parallel_shard_degree": "dp_shard",
    "data_parallel_replicate_degree": "dp_replicate",
    "data_parallel_degree": "dp_replicate",
    "dp": "dp_replicate",
    "tensor_parallel_degree": "tp_degree",
    "tp_degree": "tp_degree",
    "tp": "tp_degree",
    "pipeline_parallel_degree": "pipeline_parallel_degree",
    "context_parallel_degree": "context_parallel_degree",
    "expert_parallel_degree": "expert_parallel_degree",
    "expert_tensor_parallel_degree": "expert_tensor_parallel_degree",
    "pp_degree": "pipeline_parallel_degree",
    "pp": "pipeline_parallel_degree",
    "cp_degree": "context_parallel_degree",
    "cp": "context_parallel_degree",
    "ep_degree": "expert_parallel_degree",
    "ep": "expert_parallel_degree",
    "etp_degree": "expert_tensor_parallel_degree",
    "etp": "expert_tensor_parallel_degree",
}

_AUTO_MODELS_YAML_KEY_MAP: Dict[str, str] = {
    "tensor_parallel_degree": "tp_size",
    "tp_degree": "tp_size",
    "tp": "tp_size",
    "pipeline_parallel_degree": "pp_size",
    "pp_degree": "pp_size",
    "pp": "pp_size",
    "context_parallel_degree": "cp_size",
    "cp_degree": "cp_size",
    "cp": "cp_size",
    "expert_parallel_degree": "ep_size",
    "ep_degree": "ep_size",
    "ep": "ep_size",
}


def _validate_strategy_and_yaml(
    config: NormalizedConfig,
    original_yaml_path: str,
) -> None:
    """Validate that resolved_strategy is set and the original YAML exists."""
    if config.resolved_strategy is None:
        raise ValueError(
            "config.resolved_strategy is None — no strategy to write. "
            "Set config.resolved_strategy first."
        )
    if not os.path.isfile(original_yaml_path):
        raise FileNotFoundError(
            f"Original YAML not found: {original_yaml_path}"
        )


def _load_yaml_to_inject(original_yaml_path: str) -> Dict[str, Any]:
    """Load the original YAML and initialize its strategy sections."""
    with open(original_yaml_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None or not isinstance(data, dict):
        raise ValueError(
            f"Original YAML {original_yaml_path} must contain a top-level mapping."
        )
    if is_auto_models_schema(data):
        if not isinstance(data.get("training"), dict):
            data["training"] = {}
        if not isinstance(data.get("accelerator"), dict):
            data["accelerator"] = {}
        if not isinstance(data.get("fsdp_config"), dict):
            data["fsdp_config"] = {}
    else:
        if "train" not in data or not isinstance(data["train"], dict):
            data["train"] = {}
        if not isinstance(data["train"].get("accelerator"), dict):
            data["train"]["accelerator"] = {}
    return data


def _check_batch_derivation(data: Dict[str, Any], resolved: Dict[str, Any]) -> None:
    """Verify the resolved strategy matches the Trainer's batch derivation.

    AutoModels has no micro-batch-number field: it derives the accumulation
    count as ``global_batch_size / (micro_batch_size * dp)``. ND applies the
    same identity, so the searched value needs no writing, but a mismatch
    would silently train a different schedule than the one that was scored.
    """
    micro_batch_num = resolved.get("micro_batch_num")
    data_parallel = resolved.get("dp")
    training = data.get("training", {})
    global_batch_size = training.get("global_batch_size")
    micro_batch_size = training.get("micro_batch_size", 1)
    if not (micro_batch_num and data_parallel and global_batch_size):
        return
    expected = micro_batch_num * micro_batch_size * data_parallel
    if expected != global_batch_size:
        raise ValueError(
            "resolved strategy is inconsistent with the trainer batch "
            f"derivation: global_batch_size={global_batch_size} != "
            f"micro_batch_num={micro_batch_num} * "
            f"micro_batch_size={micro_batch_size} * dp={data_parallel}"
        )


def _inject_activation_checkpoint(data: Dict[str, Any], mode: str,
                                  layers: Optional[Sequence[int]] = None, chosen: bool = True) -> None:
    """Set the activation checkpoint the search chose.

    The AutoModels schema states the mode as ``activation_checkpoint.mode``
    and, where only some layers recompute, names those layers under
    ``activation_checkpoint.full.recompute_layer``: the trainer's full mode
    recomputes every block the selection names, and every block it
    discovers where no selection narrows it. The older schema states the
    mode as ``train.gradient_checkpointing.activation_checkpoint``, where
    ``off`` is spelled ``none``, and states no selection.

    Where the search chose the recompute, a ``full`` section the train yaml
    states gives way to its selection, which the plan was priced with: the
    plan is the whole model's, every layer of it priced under the mode the
    plan gives that layer, and the train yaml's own selection would run
    another model than the one priced. The search priced no
    ``exclude_region`` either, and a save region outside the new selection
    is one the trainer refuses. Where the search chose no recompute, the
    stated section is what ND priced and stands as it is.

    Args:
        data: The train yaml to write the choice into, in place.
        mode: ``off``, or ``full`` for the layers *layers* names, every
            layer where it names none.
        layers: The layers that recompute, where only some of them do;
            None or empty where every layer runs *mode*.
        chosen: Whether the search chose the recompute (``CHOSEN_RECOMPUTE``)
            rather than pricing the one the yaml states.

    Raises:
        ValueError: For *layers* in the older schema, which states no
            selection, or beside a mode that is not ``full``.
    """
    if is_auto_models_schema(data):
        section = data.get("activation_checkpoint")
        if not isinstance(section, dict):
            section = data["activation_checkpoint"] = {}
        if layers and mode != "full":
            raise ValueError(
                f"the search chose mode {mode!r} for layers {list(layers)}, and "
                "activation_checkpoint.full.recompute_layer names the layers of full recompute alone"
            )
        before = section.get("mode", "off")
        section["mode"] = mode
        # The replaced schema stated a mode per layer under a ``layers`` key
        # the trainer never declared: it is no selection the trainer reads.
        section.pop("layers", None)
        stated = section.pop("full", None)
        if layers:
            section["full"] = {"recompute_layer": [int(layer) for layer in layers]}
        elif stated is not None and not chosen:
            # ND priced the layers this names, and the search chose no
            # recompute of its own to replace them with.
            section["full"] = stated
        if stated is not None and stated != section.get("full"):
            logger.info("activation_checkpoint.full %s in the train yaml, %s in the resolved yaml: "
                        "writing the layers the search priced", stated, section.get("full", "none"))
    else:
        if layers:
            raise ValueError(
                "the search chose the layers that recompute, which only the AutoModels schema's "
                "activation_checkpoint.full.recompute_layer names; the train yaml uses train.gradient_checkpointing"
            )
        checkpointing = data["train"].get("gradient_checkpointing")
        if not isinstance(checkpointing, dict):
            checkpointing = data["train"]["gradient_checkpointing"] = {}
        before = checkpointing.get("activation_checkpoint", "none")
        checkpointing["activation_checkpoint"] = "none" if mode == "off" else mode
    if {"none": "off"}.get(before, before) != mode:
        logger.info(
            "activation checkpoint mode %s in the train yaml, %s in the search: writing the searched mode",
            before, mode,
        )


def _drop_cost_model_context(data: Dict[str, Any]) -> Dict[str, Any]:
    """Leave out the cost model's own ``context`` section, which the trainer's AutoModels schema refuses.

    A train.yaml the search reads states its pricing options there, such as
    ``context.census``; the trainer has no such section and refuses the
    whole file over it.

    Returns:
        The section left out, empty when there was none: some of its options
        decide what else the resolved yaml must state.
    """
    if not is_auto_models_schema(data):
        return {}
    context = data.pop("context", None)
    if context is not None:
        logger.info("context states how the cost model prices the run, and the trainer refuses it: "
                    "left out of the resolved yaml")
    return context if isinstance(context, dict) else {}


def _inject_expert_shard(data: Dict[str, Any], resolved: Dict[str, Any]) -> None:
    """Shard each routed expert over the whole expert data-parallel group, as the search priced it.

    A train.yaml stating ``context.expert_shard: group`` is priced with each
    strategy's routed experts sharded, under expert parallelism, over its
    whole expert data-parallel group: the stage's DP x CP x TP ranks over EP,
    as the sweep launches it. The trainer shards an expert over
    ``fsdp_config.edp_shard_size`` ranks of that group and replicates it over
    the rest, so the value the train.yaml states for its own EP would launch
    another sharding than the one priced. Without expert parallelism the
    trainer builds no expert mesh, and the stated value is left as it is.
    """
    accelerator = data["accelerator"]
    expert_parallel = int(accelerator.get("ep_size") or 1)
    if expert_parallel <= 1:
        return
    if "dp" not in resolved:
        logger.warning("context.expert_shard is group but the search states no DP: "
                       "fsdp_config.edp_shard_size left as the train yaml states it")
        return
    ranks = int(resolved["dp"]) * int(accelerator.get("cp_size") or 1) * int(accelerator.get("tp_size") or 1)
    group = ranks // expert_parallel
    stated = data["fsdp_config"].get("edp_shard_size")
    if stated is not None and int(stated) != group:
        logger.info("edp_shard_size %s in the train yaml, the whole expert group of %d in the search: "
                    "writing the group", stated, group)
    data["fsdp_config"]["edp_shard_size"] = group


def _inject_resolved_strategy(data: Dict[str, Any], resolved: Dict[str, Any], chosen: bool = True) -> None:
    """Inject resolved strategy values into the YAML data dict.

    *chosen* says whether the search chose the recompute, which decides
    whose activation checkpoint the resolved yaml states
    (:func:`_inject_activation_checkpoint`).
    """
    if resolved.get("activation_checkpoint"):
        _inject_activation_checkpoint(data, resolved["activation_checkpoint"],
                                      resolved.get("activation_checkpoint_layers"), chosen)
    if is_auto_models_schema(data):
        accelerator = data["accelerator"]
        for src_key, dst_key in _AUTO_MODELS_YAML_KEY_MAP.items():
            if src_key in resolved:
                accelerator[dst_key] = int(resolved[src_key])

        dp_shard_size = resolved.get("dp_shard")
        if dp_shard_size is None:
            dp_shard_size = resolved.get(
                "data_parallel_shard_degree",
                resolved.get("dp"),
            )
        if dp_shard_size is not None:
            data["fsdp_config"]["dp_shard_size"] = int(dp_shard_size)
        if "global_batch_size" in resolved:
            data["training"]["global_batch_size"] = int(
                resolved["global_batch_size"]
            )
        _check_batch_derivation(data, resolved)
        return

    train = data["train"]
    accel = train["accelerator"]

    for src_key, dst_key in _YAML_KEY_MAP.items():
        if src_key in resolved:
            accel[dst_key] = int(resolved[src_key])

    if "global_batch_size" in resolved:
        train["global_batch_size"] = int(resolved["global_batch_size"])

    if "micro_batch_num" in resolved:
        train["micro_batch_num"] = int(resolved["micro_batch_num"])


def _write_output_yaml(
    data: Dict[str, Any],
    output_path: str,
    overwrite: bool,
    original_yaml_path: str,
) -> None:
    """Write the data dict to the output YAML file."""
    write_path = original_yaml_path if overwrite else output_path

    parent_dir = os.path.dirname(os.path.abspath(write_path))
    if parent_dir and not os.path.isdir(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    with open(write_path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)

    logger.info(
        "Resolved YAML written to %s (overwrite=%s)",
        write_path, overwrite,
    )


def write_strategy_config(
    config: NormalizedConfig,
    output_path: str,
    fmt: str = "json",
) -> None:
    """Write a normalized configuration to a file.

    Args:
        config: The normalized configuration to serialize.
        output_path: Destination file path.
        fmt: Output format, ``"json"`` (default) only.

    Raises:
        ValueError: If the output format is unsupported.
        OSError: If the file cannot be written.
    """
    data = config.to_dict()

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir and not os.path.isdir(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    try:
        if fmt == "json":
            _write_json(data, output_path)
        else:
            raise ValueError(
                f"Unsupported output format: {fmt!r}. "
                "Supported format: 'json'"
            )
    except OSError as exc:
        raise OSError(f"Failed to write config to {output_path}: {exc}") from exc

    logger.info("Strategy config written to %s", output_path)


def write_resolved_strategy(
    config: NormalizedConfig,
    output_path: str,
    fmt: str = "json",
) -> None:
    """Write only the resolved strategy to a file.

    This produces a compact config snippet suitable for consumption
    by training scripts.

    Args:
        config: The normalized configuration (must have ``resolved_strategy`` set).
        output_path: Destination file path.
        fmt: Output format, ``"json"`` (default) only.

    Raises:
        ValueError: If ``resolved_strategy`` is ``None``.
    """
    if config.resolved_strategy is None:
        raise ValueError("config.resolved_strategy is None — no strategy to write")

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir and not os.path.isdir(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    data = {"resolved_strategy": dict(config.resolved_strategy)}

    try:
        if fmt == "json":
            _write_json(data, output_path)
        else:
            raise ValueError(
                f"Unsupported output format: {fmt!r}. "
                "Supported format: 'json'"
            )
    except OSError as exc:
        raise OSError(f"Failed to write resolved strategy to {output_path}: {exc}") from exc

    logger.info("Resolved strategy written to %s", output_path)


def write_ppb_config(
    config: NormalizedConfig,
    output_path: str,
) -> None:
    """Write a PPB (PR524 pipeline balancer) input JSON file.

    Writes the PP-relevant fields from ``NormalizedConfig``
    in a structure compatible with ``args_for_pipeline_parallel.json``.

    Args:
        config: The normalized configuration.
        output_path: Destination JSON file path.

    Raises:
        OSError: If the file cannot be written.
    """
    model = config.model_spec
    pp_cfg = config.pp_config
    constraint = config.constraint

    ppb_data = {
        "llm_class": "0",
        "train_yaml": "",
        "mindformers_dir": "",
        "layer_ratio": 0.33,
        "backward_ratio": 2.0,
        "head_loss": 1.5,
        "recompute_ratio": 1,
        "time_limit": 2147483647,
        "dryrun": True,
        "check": True,
        "fit_level": 0,
        "extract": False,
        "env_json": "./config/env_config.json",
        "dryrun_lim": 16,
        "_hyper_model": {
            "num_hidden_layers": model.get("num_hidden_layers", 0),
            "hidden_size": model.get("hidden_size", 0),
            "num_attention_heads": model.get("num_attention_heads", 0),
            "vocab_size": model.get("vocab_size", 0),
            "max_position_embeddings": model.get("max_position_embeddings", 4096),
            "moe_enabled": model.get("moe_enabled", False),
            "num_experts": model.get("num_experts", 1),
        },
        "_hyper_pp": {
            "pp_degree": _resolve_pp_degree(pp_cfg),
            "stage_partition_mode": pp_cfg.get("stage_partition_mode", "uniform"),
            "micro_batch_num": pp_cfg.get("micro_batch_num", 1),
            "layer_offset_range": list(pp_cfg.get("layer_offset_range", (0, 0))),
            "layer_recompute_layers": pp_cfg.get("layer_recompute_layers", []),
        },
        "_hyper_constraint": {
            "global_batch_size": constraint.get("global_batch_size", 0),
            "memory_limit_gb": constraint.get("memory_limit_gb", 0.0),
        },
    }

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir and not os.path.isdir(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(ppb_data, fh, indent=4)
            fh.write("\n")
    except OSError as exc:
        raise OSError(f"Failed to write PPB config to {output_path}: {exc}") from exc

    logger.info("PPB config stub written to %s", output_path)


def _apply_searched_batch_size(data: Dict[str, Any], config: NormalizedConfig) -> None:
    """Write the global batch size the search actually optimised for.

    ``-b`` and ``constraint.global_batch_size`` override the train.yaml for
    the search, so leaving the original value in place would either emit a
    config the trainer derives a different schedule from, or fail the batch
    check below with two numbers and no hint of where either came from.
    """
    searched = int(config.constraint.get("global_batch_size", 0) or 0)
    if not searched:
        return
    section = data.get("training") if is_auto_models_schema(data) else data.get("train")
    if not isinstance(section, dict):
        return
    # Only when the strategy really was scored at that batch size; otherwise
    # the check below is the right place for the disagreement to surface.
    resolved = config.resolved_strategy or {}
    implied = (
        int(resolved.get("micro_batch_num", 0) or 0)
        * int(section.get("micro_batch_size", 1) or 1)
        * int(resolved.get("dp", 0) or 0)
    )
    if implied != searched:
        return
    current = section.get("global_batch_size")
    if current is not None and int(current) != searched:
        logger.info(
            "global_batch_size %s in the train yaml, %s in the search: "
            "writing the searched value", current, searched,
        )
    section["global_batch_size"] = searched


def write_resolved_yaml(
    config: NormalizedConfig,
    original_yaml_path: str,
    output_path: str,
    overwrite: bool = False,
) -> None:
    """Write a resolved strategy into a HyperParallel YAML file.

    Copies the original ``train.yaml`` and replaces the parallel
    dimension fields with the resolved strategy values.  This produces
    a complete, immediately launchable training configuration: an
    AutoModels one leaves out the cost model's ``context`` section, which
    the trainer refuses.

    The resolved strategy is read from ``config.resolved_strategy``.
    Supported keys: ``dp_shard``, ``dp_replicate``, ``tp_degree``,
    ``pipeline_parallel_degree``, ``context_parallel_degree``,
    ``expert_parallel_degree``, ``global_batch_size``,
    ``activation_checkpoint``, the mode every layer runs where
    ``activation_checkpoint_layers`` names none and the mode its layers
    run where it names some; a search that chose no recompute of its own
    leaves the ``full`` section the train yaml states, whose layers it
    priced. An AutoModels
    train.yaml stating ``context.expert_shard: group`` also gets the
    ``fsdp_config.edp_shard_size`` its experts were priced with.

    Args:
        config: NormalizedConfig with ``resolved_strategy`` set.
        original_yaml_path: Path to the original ``train.yaml``.
        output_path: Destination file path for the resolved YAML.
        overwrite: If ``True``, write to ``original_yaml_path`` instead
            of ``output_path`` (default ``False``).

    Raises:
        ValueError: If ``resolved_strategy`` is ``None``.
        FileNotFoundError: If ``original_yaml_path`` does not exist.
    """
    _validate_strategy_and_yaml(config, original_yaml_path)
    data = _load_yaml_to_inject(original_yaml_path)
    context = _drop_cost_model_context(data)
    _apply_searched_batch_size(data, config)
    _inject_resolved_strategy(data, config.resolved_strategy,
                              config.estimator.get("recompute_strategy") in CHOSEN_RECOMPUTE)
    if context.get("expert_shard") == "group":
        _inject_expert_shard(data, config.resolved_strategy)
    _write_output_yaml(data, output_path, overwrite, original_yaml_path)


def normalized_to_summary(config: NormalizedConfig) -> Dict[str, Any]:
    """Generate a human-readable summary of the configuration.

    Args:
        config: The normalized configuration to summarize.

    Returns:
        A dictionary with summary fields suitable for logging or display.
    """
    model = config.model_spec
    cluster = config.cluster_spec
    search = config.search_space
    constraint = config.constraint
    estimator = config.estimator
    pp_cfg = config.pp_config

    return {
        "model": {
            "name": model.get("name", "unknown"),
            "num_hidden_layers": model.get("num_hidden_layers", 0),
            "hidden_size": model.get("hidden_size", 0),
            "intermediate_size": model.get("intermediate_size", 0),
            "num_attention_heads": model.get("num_attention_heads", 0),
            "num_key_value_heads": model.get("num_key_value_heads", 0),
            "vocab_size": model.get("vocab_size", 0),
            "max_position_embeddings": model.get("max_position_embeddings", 0),
            "moe_enabled": model.get("moe_enabled", False),
            "num_experts": model.get("num_experts", 0),
        },
        "cluster": {
            "num_nodes": cluster.get("num_nodes", 0),
            "cards_per_node": cluster.get("cards_per_node", 0),
            "total_cards": (
                cluster.get("num_nodes", 0) * cluster.get("cards_per_node", 0)
            ),
            "device_memory_gb": cluster.get("device_memory_gb", 0),
            "device_type": cluster.get("device_type", "unknown"),
        },
        "search_space": dict(sorted(search.items())),
        "constraints": {
            "global_batch_size": constraint.get("global_batch_size", 0),
            "memory_limit_gb": constraint.get("memory_limit_gb", 0.0),
            "fixed_dimensions": {
                k: constraint.get(f"fixed_{k}_degree")
                for k in ("dp", "tp", "pp", "cp", "ep")
                if constraint.get(f"fixed_{k}_degree") is not None
            },
        },
        "estimator": {
            "type": estimator.get("type", "symbolic"),
            "recompute_strategy": estimator.get("recompute_strategy", "none"),
        },
        "pipeline": {
            "pp_degree": _resolve_pp_degree(pp_cfg),
            "stage_partition_mode": pp_cfg.get("stage_partition_mode", "uniform"),
            "micro_batch_num": pp_cfg.get("micro_batch_num", 1),
        },
        "resolved_strategy": config.resolved_strategy,
    }
