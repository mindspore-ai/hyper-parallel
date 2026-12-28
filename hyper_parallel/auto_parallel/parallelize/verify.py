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
"""Check a generated recipe and launch script before anything is written."""

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from hyper_parallel.auto_parallel.parallelize.diagnostics import Diagnostic
from hyper_parallel.auto_parallel.parallelize.prepare import Recipe
from hyper_parallel.auto_parallel.parallelize.search import Cluster
from hyper_parallel.data.batching import calculate_num_micro_batches
from hyper_parallel.distributed.mesh import (
    ParallelTopologySpec,
    resolve_parallel_layout,
)
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.resolver import ConfigResolutionError


logger = logging.getLogger(__name__)

# The import failure of a recipe's own target, which says the generation host
# cannot import the run's code rather than that the recipe is wrong.
UNIMPORTABLE_TARGET = "could not be imported"


@dataclass
class Verification:
    """What the local checks found.

    Args:
        diagnostics: The problems and notes the checks produced.
        passed: The checks that held, one line each.
        needs_tensor_context_pin: Whether the training sequence length rules
            out the tensor and context degrees the strategy took, so that
            holding them at one is the way to keep the run valid.
    """

    diagnostics: List[Diagnostic] = field(default_factory=list)
    passed: List[str] = field(default_factory=list)
    needs_tensor_context_pin: bool = False

    def extend(self, other: "Verification") -> None:
        """Take in what *other* found.

        Args:
            other: The verification to merge into this one.
        """
        self.diagnostics.extend(other.diagnostics)
        self.passed.extend(other.passed)
        self.needs_tensor_context_pin = self.needs_tensor_context_pin or other.needs_tensor_context_pin


def _section(data: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Return the mapping *name* holds, empty where it holds none."""
    section = data.get(name)
    return section if isinstance(section, dict) else {}


def _degree(section: Dict[str, Any], name: str) -> int:
    """Return a degree a section states, one where it states none."""
    value = section.get(name, 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return 1
    return value


def verify_topology(data: Dict[str, Any], cluster: Cluster) -> Verification:
    """Check the parallel degrees against the cards the run launches on.

    Args:
        data: The multi-card recipe the generator built.
        cluster: The cluster the run launches on.

    Returns:
        The checks that held and the problems found.
    """
    verification = Verification()
    accelerator = _section(data, "accelerator")
    fsdp = _section(data, "fsdp_config")
    spec = ParallelTopologySpec(
        tp_size=_degree(accelerator, "tp_size"),
        cp_size=_degree(accelerator, "cp_size"),
        pp_size=_degree(accelerator, "pp_size"),
        ep_size=_degree(accelerator, "ep_size"),
        dp_shard_size=_degree(fsdp, "dp_shard_size"),
        edp_shard_size=_degree(fsdp, "edp_shard_size"),
        sequence_parallel=bool(accelerator.get("sequence_parallel", False)),
        loss_parallel=bool(accelerator.get("loss_parallel", False)),
        vp_size=_degree(accelerator, "vp_size"),
        vdp_shard_size=_degree(fsdp, "vdp_shard_size"),
    )
    try:
        layout = resolve_parallel_layout(spec, cluster.cards)
    except ValueError as exc:
        verification.diagnostics.append(Diagnostic(
            "error", "accelerator", f"Invalid layout for {cluster.cards} devices: {exc}",
            "Adjust the device count or rerun the search.",
        ))
        return verification
    verification.passed.append(
        f"Topology: dp={layout.dp_size} dp_replicate={layout.dp_replicate_size} "
        f"dp_shard={spec.dp_shard_size} tp={spec.tp_size} cp={spec.cp_size} "
        f"pp={spec.pp_size} ep={spec.ep_size} across {cluster.cards} devices"
    )
    training = data["training"]
    batch = training["global_batch_size"]
    micro = training["micro_batch_size"]
    try:
        count = calculate_num_micro_batches(batch, micro, layout.dp_size)
    except ValueError as exc:
        verification.diagnostics.append(Diagnostic(
            "error", "training.global_batch_size", str(exc), "Adjust the batch size or device count.",
        ))
        return verification
    verification.passed.append(f"Batch size: {batch} = {count} × {micro} × {layout.dp_size}")
    return verification


def verify_sequence(recipe: Recipe, data: Dict[str, Any]) -> Verification:
    """Check the training sequence length against the degrees that slice it.

    Args:
        recipe: The input recipe the run states.
        data: The multi-card recipe the generator built.

    Returns:
        The checks that held and the problems found.
    """
    verification = Verification()
    accelerator = _section(data, "accelerator")
    tensor = _degree(accelerator, "tp_size")
    context = _degree(accelerator, "cp_size")
    alignment = tensor * context
    if alignment > 1 and recipe.seq_len % alignment:
        suggested = -(-recipe.seq_len // alignment) * alignment
        verification.needs_tensor_context_pin = True
        verification.diagnostics.append(Diagnostic(
            "error", recipe.seq_len_field,
            f"The collator requires sequence length {recipe.seq_len} to be divisible by tp×cp={alignment}.",
            f"Set {recipe.seq_len_field} to {suggested}.",
        ))
        return verification
    if context > 1 and recipe.seq_len % (context * 2):
        suggested = -(-recipe.seq_len // (context * 2)) * (context * 2)
        verification.needs_tensor_context_pin = True
        verification.diagnostics.append(Diagnostic(
            "error", recipe.seq_len_field,
            f"Context parallelism requires sequence length {recipe.seq_len} to be divisible by cp×2={context * 2}.",
            f"Set {recipe.seq_len_field} to {suggested}.",
        ))
        return verification
    verification.passed.append(f"Sequence length {recipe.seq_len} is divisible by tp×cp={alignment}.")
    return verification


def verify_recipe_file(path: Path) -> Verification:
    """Check that the trainer's own resolver accepts the recipe.

    A target the generation host cannot import is reported as a warning: the
    recipe may be right for the training host, which is where it runs.

    Args:
        path: The recipe file to resolve.

    Returns:
        The checks that held and the problems found.
    """
    verification = Verification()
    try:
        load_training_config(path)
    except ConfigResolutionError as exc:
        text = str(exc)
        if UNIMPORTABLE_TARGET in text:
            verification.diagnostics.append(Diagnostic(
                "warning", str(path),
                f"Skipped trainer validation because a configured module could not be imported: {text}",
                "Check _target_ paths or rerun where the modules are available.",
            ))
            return verification
        verification.diagnostics.append(Diagnostic(
            "error", str(path), f"Trainer rejected the config: {text}", "Fix the indicated field in the input recipe.",
        ))
        return verification
    verification.passed.append("Trainer validation passed for fields, types and allowed values.")
    return verification


def verify_launch_script(path: Path, cluster: Cluster) -> Verification:
    """Check the launch script's syntax and the cluster it launches.

    Args:
        path: The script to check.
        cluster: The cluster the run launches on.

    Returns:
        The checks that held and the problems found.
    """
    verification = Verification()
    completed = subprocess.run(
        ["/bin/bash", "-n", str(path)], check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        verification.diagnostics.append(Diagnostic(
            "error", str(path), f"Script syntax error: {completed.stderr.strip()}", "Regenerate the launch script.",
        ))
        return verification
    text = path.read_text(encoding="utf-8")
    for expected in (f"NPROC_PER_NODE:-{cluster.cards_per_node}", f"NNODES:-{cluster.num_nodes}"):
        if expected not in text:
            verification.diagnostics.append(Diagnostic(
                "error", str(path), f"Missing launch default: {expected}", "Regenerate the launch script.",
            ))
            return verification
    verification.passed.append(
        f"Valid script. Default layout (nodes × devices per node): {cluster.num_nodes} × {cluster.cards_per_node}"
    )
    return verification
