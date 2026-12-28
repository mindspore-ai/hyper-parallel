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
"""Generate a multi-card recipe, its launch script and a report from an AutoModels recipe."""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hyper_parallel.auto_parallel.parallelize.diagnostics import Diagnostic, raise_for_errors
from hyper_parallel.auto_parallel.parallelize.emit import (
    CONFIG_NAME,
    LAUNCH_NAME,
    build_parallel_yaml,
    dump_yaml,
    render_launch_script,
    render_report,
    write_outputs,
)
from hyper_parallel.auto_parallel.parallelize.prepare import Recipe, check_recipe, load_recipe
from hyper_parallel.auto_parallel.parallelize.search import (
    CENSUS_MARKER,
    DEFAULT_MEMORY_RESERVE_GB,
    Cluster,
    Strategy,
    build_cluster,
    build_search_config,
    search,
)
from hyper_parallel.auto_parallel.parallelize.verify import (
    Verification,
    verify_launch_script,
    verify_recipe_file,
    verify_sequence,
    verify_topology,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationResult:
    """What one run of the generator produced.

    Args:
        recipe: The input recipe the run states.
        cluster: The cluster the strategy was priced on.
        strategy: The strategy the search or a fallback chose.
        diagnostics: Every warning the generator collected.
        paths: The files written, the recipe first.
        report: The report's text.
    """

    recipe: Recipe
    cluster: Cluster
    strategy: Strategy
    diagnostics: List[Diagnostic]
    paths: List[Path]
    report: str


def _verify(
    data: Dict[str, Any],
    script: str,
    recipe: Recipe,
    cluster: Cluster,
    diagnostics: List[Diagnostic],
) -> Verification:
    """Run every local check on a candidate recipe, without writing an output.

    Args:
        data: The multi-card recipe the generator built.
        script: The launch script's text.
        recipe: The input recipe the run states.
        cluster: The cluster the run launches on.
        diagnostics: What building the search config assumed.

    Returns:
        What the checks found.
    """
    verification = Verification(diagnostics=list(diagnostics))
    verification.extend(verify_topology(data, cluster))
    verification.extend(verify_sequence(recipe, data))
    with tempfile.TemporaryDirectory() as directory:
        config_path = Path(directory) / CONFIG_NAME
        config_path.write_text(dump_yaml(data), encoding="utf-8")
        verification.extend(verify_recipe_file(config_path))
        launch_path = Path(directory) / LAUNCH_NAME
        launch_path.write_text(script, encoding="utf-8")
        verification.extend(verify_launch_script(launch_path, cluster))
    return verification


def _attempt(
    recipe: Recipe,
    cluster: Cluster,
    script: str,
    *,
    census: bool,
    pin_tensor_and_context: bool,
) -> Tuple[Strategy, Dict[str, Any], Verification, bool]:
    """Search once, build the recipe and check it.

    Args:
        recipe: The input recipe the run states.
        cluster: The cluster to price on.
        script: The launch script's text.
        census: Whether to measure the layers rather than price them.
        pin_tensor_and_context: Whether to hold tensor and context parallelism
            at one.

    Returns:
        The strategy, the recipe built from it, what the checks found and
        whether the layers were measured.
    """
    config, diagnostics = build_search_config(
        recipe, cluster, census=census, pin_tensor_and_context=pin_tensor_and_context,
    )
    strategy = search(config, recipe, cluster)
    data = build_parallel_yaml(recipe, strategy)
    verification = _verify(data, script, recipe, cluster, diagnostics)
    measured = CENSUS_MARKER in config.model_spec
    return strategy, data, verification, measured


def parallelize(
    yaml_path: str,
    cards: int,
    *,
    out_dir: str,
    device: Optional[str] = None,
    device_memory_gb: Optional[float] = None,
    reserve_gb: float = DEFAULT_MEMORY_RESERVE_GB,
    census: bool = True,
) -> GenerationResult:
    """Optimize a single-device or distributed AutoModels recipe for a device count.

    Write outputs after local validation. An existing train_parallel.yaml
    in the output directory is replaced even when it is also the input.

    Args:
        yaml_path: The input AutoModels ``train.yaml``.
        cards: The cards the run launches on.
        out_dir: Where to write the recipe, the launch script and the report.
        device: The device as the user names it; ``None`` takes the default
            and says so.
        device_memory_gb: What one device holds; ``None`` takes the default
            and says so.
        reserve_gb: What the allocator holds beyond what a run allocates.
        census: Whether to measure the layers rather than price them by
            formula. Actual memory use may exceed either estimate.

    Returns:
        What the run produced.

    Raises:
        GenerationError: If the recipe, the cluster or the strategy leaves
            something the user has to change or the run cannot do.
    """
    recipe = load_recipe(yaml_path)
    diagnostics = check_recipe(recipe)
    cluster, cluster_diagnostics = build_cluster(
        cards,
        device=device,
        device_memory_gb=device_memory_gb,
        reserve_gb=reserve_gb,
    )
    diagnostics.extend(cluster_diagnostics)
    raise_for_errors(diagnostics)

    script = render_launch_script(cluster)
    strategy, data, verification, measured = _attempt(
        recipe, cluster, script, census=census, pin_tensor_and_context=False,
    )
    if verification.needs_tensor_context_pin:
        diagnostics.append(Diagnostic(
            "warning", recipe.seq_len_field,
            "Sequence length is incompatible with the selected TP or CP degree. Retrying with tp=cp=1.",
            f"Set {recipe.seq_len_field} to a multiple of tp×cp to allow tensor and context parallelism.",
        ))
        strategy, data, verification, measured = _attempt(
            recipe, cluster, script, census=census, pin_tensor_and_context=True,
        )
    diagnostics.extend(verification.diagnostics)
    raise_for_errors(diagnostics)

    report = render_report(
        recipe, cluster, strategy, diagnostics, verification.passed, census=measured,
    )
    paths = write_outputs(out_dir, data, script, report)
    return GenerationResult(
        recipe=recipe,
        cluster=cluster,
        strategy=strategy,
        diagnostics=diagnostics,
        paths=paths,
        report=report,
    )
