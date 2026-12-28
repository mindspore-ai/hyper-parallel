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
"""Synthesize the cluster, open the search space and search with an FSDP fallback."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hyper_parallel.auto_parallel.config_adapter import (
    NoFeasibleStrategyError,
    NormalizedConfig,
    build_hp_yaml_config,
    resolve_device_type,
    search_strategies,
)
from hyper_parallel.auto_parallel.parallelize.diagnostics import Diagnostic, GenerationError, raise_for_errors
from hyper_parallel.auto_parallel.parallelize.prepare import Recipe
from hyper_parallel.auto_parallel.sapp_nd.nd.common.hardware import device_map


logger = logging.getLogger(__name__)

# The spec key a census fills in, which a spec priced by formula alone lacks.
CENSUS_MARKER = "activations"

DEFAULT_DEVICE = "A2"
DEFAULT_DEVICE_MEMORY_GB = 64.0
DEFAULT_MEMORY_RESERVE_GB = 10.0


@dataclass(frozen=True)
class Cluster:
    """The cluster a strategy is priced on.

    Args:
        cards: The cards the run launches on.
        num_nodes: The nodes they are spread over.
        cards_per_node: The cards each node holds.
        device_type: The sapp_nd device code, such as ``"A2"``.
        device_memory_gb: What one device holds.
        budget_gb: What the search may allocate on one device, the device
            memory less the reserve the allocator takes beyond it.
    """

    cards: int
    num_nodes: int
    cards_per_node: int
    device_type: str
    device_memory_gb: float
    budget_gb: float


@dataclass(frozen=True)
class Strategy:
    """The strategy the generator runs, and where it came from.

    Args:
        result: What :func:`search_strategies` returned.
        level: ``"search"`` for the searched strategy, ``"fsdp"`` for the
            FSDP-only fallback, ``"fsdp_mbs1"`` for the fallback at a
            micro-batch size of one.
        micro_batch_size: The micro-batch size the strategy was priced at.
        sequence_parallel: Whether the run shards its sequence dimension.
        reason: Why a fallback was taken, empty at ``"search"``.
    """

    result: Dict[str, Any]
    level: str
    micro_batch_size: int
    sequence_parallel: bool
    reason: str


def _nearest_multiples(cards: int, step: int) -> List[int]:
    """Return the multiples of *step* around *cards*, nearest first."""
    lower = cards - cards % step
    return [value for value in (lower, lower + step) if value > 0]


def build_cluster(
    cards: int,
    *,
    device: Optional[str] = None,
    device_memory_gb: Optional[float] = None,
    reserve_gb: float = DEFAULT_MEMORY_RESERVE_GB,
) -> Tuple[Cluster, List[Diagnostic]]:
    """Turn a card count into the cluster the search prices.

    Args:
        cards: The cards the run launches on.
        device: The device as the user names it; ``None`` takes
            :data:`DEFAULT_DEVICE` and says so.
        device_memory_gb: What one device holds; ``None`` takes
            :data:`DEFAULT_DEVICE_MEMORY_GB` and says so.
        reserve_gb: What the allocator holds beyond what a run allocates.

    Returns:
        The cluster and the diagnostics about what was assumed.

    Raises:
        GenerationError: If the device is unknown, the cards do not split into
            nodes, or the reserve leaves no budget.
    """
    diagnostics: List[Diagnostic] = []
    if cards <= 0:
        raise_for_errors([Diagnostic("error", "--cards", f"Invalid device count: {cards}", "Use a positive integer.")])

    if device is None:
        device = DEFAULT_DEVICE
        diagnostics.append(Diagnostic(
            "warning", "--device", f"No device specified, assuming {DEFAULT_DEVICE}.", "Set --device to confirm.",
        ))
    code = resolve_device_type(device)
    if code not in device_map:
        raise_for_errors([Diagnostic(
            "error", "--device",
            f"Unsupported device: {device!r}",
            f"Choose from {', '.join(sorted(device_map))}.",
        )])
    node_size = device_map[code].intra_node_num()
    cards_per_node = min(cards, node_size)
    if cards % cards_per_node:
        raise_for_errors([Diagnostic(
            "error", "--cards",
            f"{cards} devices cannot fill nodes of {cards_per_node} devices each.",
            f"Choose a device count from {_nearest_multiples(cards, cards_per_node)}.",
        )])

    if device_memory_gb is None:
        device_memory_gb = DEFAULT_DEVICE_MEMORY_GB
        diagnostics.append(Diagnostic(
            "warning", "--device-memory-gb",
            f"No memory size specified, assuming {DEFAULT_DEVICE_MEMORY_GB:g} GB per device.",
            "Set --device-memory-gb to confirm the capacity.",
        ))
    budget_gb = float(device_memory_gb) - float(reserve_gb)
    if budget_gb <= 0:
        raise_for_errors([Diagnostic(
            "error", "--memory-reserve-gb",
            f"Reserving {reserve_gb:g} GB leaves no usable memory on a {device_memory_gb:g} GB device.",
            "Reduce --memory-reserve-gb or check --device-memory-gb.",
        )])

    cluster = Cluster(
        cards=cards,
        num_nodes=cards // cards_per_node,
        cards_per_node=cards_per_node,
        device_type=code,
        device_memory_gb=float(device_memory_gb),
        budget_gb=budget_gb,
    )
    return cluster, diagnostics


def _read_model(raw: Dict[str, Any], diagnostics: List[Diagnostic]) -> NormalizedConfig:
    """Retry a failed layer census once without carrying a blocking error into the retry."""
    context = raw["context"]
    try:
        return build_hp_yaml_config(raw)
    except Exception as exc:  # pylint: disable=broad-except
        if not context.pop("census", False):
            raise GenerationError([Diagnostic("error", "model", str(exc), "Check the model configuration.")]) from exc
        context.pop("census_spec", None)
        diagnostics.append(Diagnostic(
            "warning", "context.census", f"Layer census failed: {exc}",
            "Using formula estimates. Check the model source to enable the census.",
        ))
    return _read_model(raw, diagnostics)


def build_search_config(
    recipe: Recipe,
    cluster: Cluster,
    *,
    census: bool = True,
    pin_tensor_and_context: bool = False,
) -> Tuple[NormalizedConfig, List[Diagnostic]]:
    """Build the config the search runs, with every degree left to the search.

    Args:
        recipe: The input recipe the run states.
        cluster: The cluster to price on.
        census: Whether to measure the layers instead of pricing them by
            formula. Both approaches estimate memory use.
        pin_tensor_and_context: Whether to hold tensor and context parallelism
            at one, which a sequence length no multiple of their product needs.

    Returns:
        The config and the diagnostics about what was assumed.

    Raises:
        GenerationError: If the recipe states no model the search can price.
    """
    diagnostics: List[Diagnostic] = []
    raw = recipe.workload()
    # The offline adapter infers the op profile from model.name. Keep this
    # search-only hint out of the trainer factory's keyword arguments.
    model = raw["model"]
    source = model.get("pretrained_model_name_or_path") or model.get("config_path")
    if isinstance(source, str) and model.get("config_overrides"):
        path = Path(source)
        model.setdefault("name", path.parent.name if path.name == "config.json" else path.name)
    raw["context"] = dict(raw.get("context") or {}, census=census)
    if not census:
        raw["context"].pop("census_spec", None)
    config = _read_model(raw, diagnostics)
    if raw["context"].get("census") and CENSUS_MARKER not in config.model_spec:
        diagnostics.append(Diagnostic(
            "warning", "context.census",
            "This model source does not support a layer census. The formula may underestimate peak memory.",
            "Set model.pretrained_model_name_or_path or model.config_path to a readable checkpoint.",
        ))

    config.cluster_spec = {
        "num_nodes": cluster.num_nodes,
        "cards_per_node": cluster.cards_per_node,
        "device_type": cluster.device_type,
        "device_memory_gb": cluster.device_memory_gb,
    }
    # ND derives the effective SP factor from the candidate TP degree.
    config.run["accelerator"]["sequence_parallel"] = bool(config.model_spec.get("use_seq_parallel", True))
    config.search_space = {}
    if pin_tensor_and_context:
        config.search_space["tensor_parallel_degree"] = [1]
        config.search_space["context_parallel_degree"] = [1]
    if "load_balance" in (recipe.raw.get("dataloader") or {}):
        config.search_space["pipeline_parallel_degree"] = [1]
    config.constraint = {
        "global_batch_size": recipe.global_batch_size,
        "memory_limit_gb": cluster.budget_gb,
    }
    config.estimator["recompute_strategy"] = "auto"
    return config, diagnostics


def _fsdp_only_space(cards: int, current: Dict[str, List[int]]) -> Dict[str, List[int]]:
    """Return *current* with every dimension but the FSDP shard held at one."""
    space = dict(current)
    space.update({
        "tensor_parallel_degree": [1],
        "pipeline_parallel_degree": [1],
        "context_parallel_degree": [1],
        "expert_parallel_degree": [1],
        "data_parallel_shard_degree": [cards],
    })
    return space


def search(config: NormalizedConfig, recipe: Recipe, cluster: Cluster) -> Strategy:
    """Search for a strategy, falling back to FSDP-only when none fits.

    The search is tried first; where it finds nothing that fits the budget, the
    same search runs with every dimension but the FSDP shard held at one, and
    then once more at a micro-batch size of one.

    Args:
        config: The config :func:`build_search_config` built.
        recipe: The recipe the run states.
        cluster: The cluster to price on.

    Returns:
        The strategy and where it came from.

    Raises:
        GenerationError: If no level of the ladder finds a strategy that fits.
    """
    use_sequence_parallel = config.run["accelerator"]["sequence_parallel"]
    micro_batch_size = recipe.micro_batch_size
    reasons: List[str] = []

    for level in ("search", "fsdp", "fsdp_mbs1"):
        if level == "fsdp":
            config.search_space = _fsdp_only_space(cluster.cards, config.search_space)
        elif level == "fsdp_mbs1":
            if micro_batch_size <= 1:
                break
            micro_batch_size = 1
            config.model_spec["local_batch_size"] = 1
        try:
            result = search_strategies(config)
        except NoFeasibleStrategyError as exc:
            reasons.append(f"{level}: {exc}")
            logger.info("search level %s found nothing: %s", level, exc)
            continue
        except ValueError as exc:
            raise GenerationError([Diagnostic(
                "error", "search", str(exc), "Check the model, training settings and search constraints.",
            )]) from exc
        tensor = int(result.get("tp", 1))
        return Strategy(
            result=result,
            level=level,
            micro_batch_size=micro_batch_size,
            sequence_parallel=use_sequence_parallel and tensor > 1,
            reason="; ".join(reasons),
        )

    raise GenerationError([Diagnostic(
        "error", "",
        "No feasible strategy found. " + ". ".join(reasons),
        "Check the batch, device count and memory budget against the reported constraints.",
    )])
