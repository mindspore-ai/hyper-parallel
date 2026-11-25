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
"""Run upstream ND with a process-local node topology supplied by this skill.

This entry owns the temporary constructor bindings. Spawned workers receive an
ordinary ND Type in their recipe, so they need no patches or framework edits.
"""
import argparse
from contextlib import contextmanager
from functools import partial
import runpy
import sys
from typing import Any, Dict, Iterator, Optional, Sequence

from hyper_parallel.auto_parallel.config_adapter import read_search_config
from hyper_parallel.auto_parallel.sapp_nd.nd import _pool
from hyper_parallel.auto_parallel.sapp_nd.nd.common import hardware


# Retain upstream constructors; never alter device registry objects or model terms.
_MACHINE = hardware.Machine
_WORKERS = _pool.Workers
ND_MODULE = "hyper_parallel.auto_parallel.sapp_nd.nd.run_nd"


def make_machine(number: Optional[int], device: Any, *, dies_per_node: int) -> Any:
    """Build an upstream machine with a private copy of its node boundary.

    Args:
        number: Total logical dies, or None for an unresolved search.
        device: Upstream device name, code, or Type.
        dies_per_node: Positive logical die count per node.

    Returns:
        An upstream Machine whose registry-backed device is left untouched.
    """
    if isinstance(dies_per_node, bool) or not isinstance(dies_per_node, int) or dies_per_node <= 0:
        raise ValueError("dies_per_node must be a positive integer")
    machine = _MACHINE(number, device)
    original = machine.device
    bounds = list(original.level_bound_number)
    bounds[0] = dies_per_node
    machine.device = hardware.Type(original.name, bounds, list(original.level_bandwidth), original.host_link)
    return machine


def topology_workers(count: int, recipe: Dict[str, Any], pool: Any = None, *, dies_per_node: int) -> Any:
    """Carry the selected topology into upstream spawn workers as a native Type.

    Args:
        count: Number of ND workers.
        recipe: Upstream worker configuration, copied before modification.
        pool: Optional pool supplied by the caller.
        dies_per_node: Node size selected for this search.

    Returns:
        The upstream worker manager with a serializable per-run device Type.
    """
    worker_recipe = dict(recipe)
    worker_recipe["device_type"] = make_machine(
        recipe["devices"], recipe["device_type"], dies_per_node=dies_per_node).device
    return _WORKERS(count, worker_recipe, pool)


@contextmanager
def topology_scope(dies_per_node: int) -> Iterator[None]:
    """Bind node-aware constructors for one standalone ND invocation, then restore them.

    Args:
        dies_per_node: Logical devices per node, validated before any binding.

    Yields:
        None while ND's main process and worker recipes use the selected topology.
    """
    make_machine(None, "A3", dies_per_node=dies_per_node)
    previous_machine, previous_workers = hardware.Machine, _pool.Workers
    hardware.Machine = partial(make_machine, dies_per_node=dies_per_node)
    _pool.Workers = partial(topology_workers, dies_per_node=dies_per_node)
    try:
        yield
    finally:
        hardware.Machine, _pool.Workers = previous_machine, previous_workers


def validate_search_config(arguments: Sequence[str], dies_per_node: int) -> None:
    """Reject a search YAML whose logical node size conflicts with the wrapper.

    Args:
        arguments: Remaining upstream ND arguments.
        dies_per_node: Node size supplied to this entry.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-s", "--search-config", dest="search_config")
    options, _ = parser.parse_known_args(arguments)
    if options.search_config:
        config = read_search_config(options.search_config)
        if config.cluster_spec.get("cards_per_node") != dies_per_node:
            raise ValueError("search-config cards_per_node must equal --dies-per-node (both count logical dies)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Consume skill-owned topology arguments and delegate everything else to ND.

    Args:
        argv: Wrapper options followed by -- and the upstream ND options.

    Returns:
        Zero when ND completes; upstream SystemExit and errors retain their status.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--dies-per-node", required=True, type=int)
    boundary = arguments.index("--") if "--" in arguments else len(arguments)
    options = parser.parse_args(arguments[:boundary])
    nd_arguments = arguments[boundary + 1:]
    if options.dies_per_node <= 0:
        parser.error("--dies-per-node must be positive")
    try:
        validate_search_config(nd_arguments, options.dies_per_node)
    except ValueError as error:
        parser.error(str(error))
    previous_argv = sys.argv
    try:
        sys.argv = [ND_MODULE, *nd_arguments]
        sys.stdout.write(f"Skill ND topology: {options.dies_per_node} dies per node\n")
        with topology_scope(options.dies_per_node):
            runpy.run_module(ND_MODULE, run_name="__main__")
    finally:
        sys.argv = previous_argv
    return 0


if __name__ == "__main__":
    sys.exit(main())
