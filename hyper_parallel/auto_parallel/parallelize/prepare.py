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
"""Read an AutoModels training recipe and check what the generator needs from it."""

import copy
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml  # type: ignore[import-untyped]

from hyper_parallel.auto_parallel._hf_model_spec import is_auto_models_schema
from hyper_parallel.auto_parallel.parallelize.diagnostics import Diagnostic, raise_for_errors
from hyper_parallel.trainer.config.data import DataLoaderConfig


logger = logging.getLogger(__name__)

SEQ_LEN_FIELD = "dataset.data_config.max_seq_len"

# Loader keys the trainer's schema has no field for.
DATALOADER_REFUSED_KEYS = ("dataloader_type", "batch_adapter")

# Options the trainer owns inside dataloader.load_balance.
LOAD_BALANCE_RESERVED_KEYS = frozenset({
    "seq_len", "local_batch_size", "dp_dim_names", "drop_last", "seed", "num_workers",
    "pin_memory", "prefetch_factor", "persistent_workers", "dataset_already_sharded",
})


@dataclass(frozen=True)
class Recipe:
    """A parsed training YAML and the facts the generator reads from it.

    Args:
        path: Where the yaml was read from.
        raw: The parsed mapping, untouched.
        seq_len: The training sequence length the recipe states.
        seq_len_field: The field that stated it.
        global_batch_size: ``training.global_batch_size``.
        micro_batch_size: ``training.micro_batch_size``.
    """

    path: str
    raw: Dict[str, Any]
    seq_len: int
    seq_len_field: str
    global_batch_size: int
    micro_batch_size: int

    def workload(self) -> Dict[str, Any]:
        """Copy the workload without the old layout, including settings tied to its stage count."""
        data = copy.deepcopy(self.raw)
        data.pop("pipeline", None)
        data.pop("activation_checkpoint", None)
        accelerator = data.get("accelerator") or {}
        for key in ("tp_size", "cp_size", "pp_size", "ep_size", "sequence_parallel", "micro_batch_num"):
            accelerator.pop(key, None)
        accelerator.update(vp_size=1, loss_parallel=False)
        data["accelerator"] = accelerator
        fsdp = data.get("fsdp_config") or {}
        fsdp.pop("dp_shard_size", None)
        fsdp.update(edp_shard_size=1, vdp_shard_size=1)
        data["fsdp_config"] = fsdp
        data["training"].pop("micro_batch_num", None)
        return data


def _section(raw: Dict[str, Any], dotted: str) -> Dict[str, Any]:
    """Return the mapping a dotted path names, empty where it names none."""
    node: Any = raw
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return {}
        node = node.get(part)
    return node if isinstance(node, dict) else {}


def _value(raw: Dict[str, Any], dotted: str) -> Any:
    """Return the value a dotted path names, ``None`` where it names none."""
    parent, _, leaf = dotted.rpartition(".")
    section = _section(raw, parent) if parent else raw
    return section.get(leaf)


def _read_yaml(path: str) -> Dict[str, Any]:
    """Read a recipe mapping, reporting what stops it as a diagnostic.

    Args:
        path: The recipe to read.

    Returns:
        The parsed mapping.

    Raises:
        GenerationError: If the file cannot be read or is no mapping.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except OSError as exc:
        raise_for_errors([Diagnostic(
            "error", path, f"Cannot read the training config: {exc}", "Check that the file exists and is readable.",
        )])
    except yaml.YAMLError as exc:
        raise_for_errors([Diagnostic(
            "error", path, f"Invalid YAML: {exc}", "Fix the YAML syntax.",
        )])
    if not isinstance(raw, dict):
        raise_for_errors([Diagnostic(
            "error", path, "The top level must be a mapping.", "Provide an AutoModels train.yaml.",
        )])
    return raw


def _read_positive_int(
    raw: Dict[str, Any], field: str, diagnostics: List[Diagnostic], default: Optional[int] = None,
) -> int:
    """Read a positive integer field, reporting its absence or its value.

    Args:
        raw: The parsed recipe.
        field: Dotted path of the field.
        diagnostics: The list to report into.
        default: The value to take where the field is absent; ``None`` makes
            its absence an error.

    Returns:
        The value read, or *default* where the field is absent.
    """
    value = _value(raw, field)
    if value is None:
        if default is None:
            diagnostics.append(Diagnostic(
                "error", field, f"Missing {field}", f"Add {field} to the YAML file.",
            ))
            return 0
        diagnostics.append(Diagnostic(
            "warning", field, f"Missing {field}, using {default}", f"Set {field} to override the default.",
        ))
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        diagnostics.append(Diagnostic(
            "error", field, f"{field}={value!r} is not a positive integer.", f"Set {field} to a positive integer.",
        ))
        return 0
    return value


def load_recipe(path: str) -> Recipe:
    """Read an AutoModels training recipe.

    Args:
        path: The AutoModels ``train.yaml`` to read.

    Returns:
        The recipe and the facts the generator prices it with.

    Raises:
        GenerationError: If the recipe cannot be read or leaves out what the
            generator needs.
    """
    raw = _read_yaml(path)
    diagnostics: List[Diagnostic] = []
    if not is_auto_models_schema(raw):
        diagnostics.append(Diagnostic(
            "error", path,
            "The training config does not use the AutoModels schema.",
            "Use an AutoModels train.yaml with model, training and accelerator sections.",
        ))
    for section in ("accelerator", "fsdp_config", "context"):
        if raw.get(section) is not None and not isinstance(raw[section], dict):
            diagnostics.append(Diagnostic("error", section, "Expected a mapping.", f"Check the {section} section."))
    seq_len = _read_positive_int(raw, SEQ_LEN_FIELD, diagnostics)
    global_batch_size = _read_positive_int(raw, "training.global_batch_size", diagnostics)
    micro_batch_size = _read_positive_int(raw, "training.micro_batch_size", diagnostics, default=1)
    raise_for_errors(diagnostics)
    return Recipe(
        path=path,
        raw=raw,
        seq_len=seq_len,
        seq_len_field=SEQ_LEN_FIELD,
        global_batch_size=global_batch_size,
        micro_batch_size=micro_batch_size,
    )


def _check_model_section(raw: Dict[str, Any], diagnostics: List[Diagnostic]) -> None:
    """Report a model section that states no dimensions to price."""
    model = _section(raw, "model")
    stated = (
        model.get("pretrained_model_name_or_path")
        or model.get("config_path")
        or _section(model, "config_overrides")
    )
    if stated:
        return
    diagnostics.append(Diagnostic(
        "error", "model",
        "The search needs a model source to determine model dimensions.",
        "Set model.pretrained_model_name_or_path, model.config_path or model.config_overrides.",
    ))


def _check_dataloader(raw: Dict[str, Any], diagnostics: List[Diagnostic]) -> None:
    """Report loader options the trainer refuses or the generator cannot price."""
    dataloader = _section(raw, "dataloader")
    internal = sorted(DataLoaderConfig.internal_options.intersection(dataloader))
    if internal:
        diagnostics.append(Diagnostic(
            "error", "dataloader",
            f"The trainer manages these dataloader options internally: {internal}",
            f"Remove {', '.join(internal)} from dataloader. Adjust the dataloader._target_ class defaults instead.",
        ))
    refused = [key for key in DATALOADER_REFUSED_KEYS if key in dataloader]
    if refused:
        diagnostics.append(Diagnostic(
            "error", "dataloader",
            f"Unsupported dataloader fields: {refused}",
            f"Remove {', '.join(refused)} from dataloader.",
        ))
    reserved = sorted(LOAD_BALANCE_RESERVED_KEYS.intersection(_section(dataloader, "load_balance")))
    if reserved:
        diagnostics.append(Diagnostic(
            "error", "dataloader.load_balance",
            f"The trainer manages these load_balance options: {reserved}",
            f"Remove {', '.join(reserved)} from dataloader.load_balance.",
        ))


def _check_packed_text(raw: Dict[str, Any], diagnostics: List[Diagnostic]) -> None:
    """Report a packed-text source whose batches the trainer refuses."""
    if _value(raw, "dataloader.get_batch.source_type") != "packed_text":
        return
    data_config = _section(raw, "dataset.data_config")
    if data_config.get("labels_are_shifted") is False:
        diagnostics.append(Diagnostic(
            "error", "dataset.data_config.labels_are_shifted",
            "packed_text batches require shifted labels.",
            "Set dataset.data_config.labels_are_shifted to true or omit it.",
        ))
    if data_config.get("create_attention_mask_in_dataloader") is False:
        diagnostics.append(Diagnostic(
            "error", "dataset.data_config.create_attention_mask_in_dataloader",
            "packed_text batches require the dataloader to generate document boundary masks.",
            "Set dataset.data_config.create_attention_mask_in_dataloader to true or omit it.",
        ))


def check_recipe(recipe: Recipe) -> List[Diagnostic]:
    """Check what a recipe states that the generator cannot carry into a multi-card run.

    Args:
        recipe: The recipe :func:`load_recipe` read.

    Returns:
        The diagnostics; those of severity ``"error"`` must be fixed before
        anything is generated.
    """
    raw = recipe.raw
    diagnostics: List[Diagnostic] = []
    _check_model_section(raw, diagnostics)
    _check_dataloader(raw, diagnostics)
    _check_packed_text(raw, diagnostics)
    if "load_balance" in _section(raw, "dataloader"):
        diagnostics.append(Diagnostic(
            "warning", "dataloader.load_balance",
            "Distributed load balancing requires a map-style dataset and disables pipeline parallelism (pp=1).",
            "Remove dataloader.load_balance to enable pipeline parallelism.",
        ))
    return diagnostics
