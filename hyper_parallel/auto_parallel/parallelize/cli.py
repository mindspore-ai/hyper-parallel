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
"""Command line of the multi-card recipe generator."""

import argparse
import logging
import os
from typing import Optional, Sequence

from hyper_parallel.auto_parallel.parallelize import GenerationError, parallelize
from hyper_parallel.auto_parallel.parallelize.search import DEFAULT_MEMORY_RESERVE_GB


logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the generator's arguments.

    Returns:
        The parser, ready to parse an argument list.
    """
    parser = argparse.ArgumentParser(
        prog="python -m hyper_parallel.auto_parallel.parallelize",
        description="Generate a multi-device training config, launch script and report from an AutoModels recipe.",
    )
    parser.add_argument("--yaml", required=True, help="Path to a single-device or distributed AutoModels YAML")
    parser.add_argument("--cards", required=True, type=int, help="Device count. Multi-node runs require full nodes.")
    parser.add_argument("--device", default=None, help="Device model, e.g. A2 or A3 (default A2)")
    parser.add_argument("--device-memory-gb", type=float, default=None, help="Memory per device in GB (default 64)")
    parser.add_argument(
        "--memory-reserve-gb", type=float, default=DEFAULT_MEMORY_RESERVE_GB,
        help=f"Memory to reserve per device in GB (default {DEFAULT_MEMORY_RESERVE_GB:g})",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory (default parallel_<cards>cards beside input)")
    parser.add_argument(
        "--no-census", action="store_true",
        help="Skip the layer census for faster estimates that may understate peak memory.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Generate a multi-card run from the arguments.

    Args:
        argv: The argument tokens, excluding the program name; ``sys.argv``
            where ``None``.

    Returns:
        ``0`` where a runnable set was written, ``1`` where diagnostics
        stopped it and nothing was written.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.yaml)), f"parallel_{args.cards}cards",
    )
    try:
        result = parallelize(
            args.yaml,
            args.cards,
            out_dir=out_dir,
            device=args.device,
            device_memory_gb=args.device_memory_gb,
            reserve_gb=args.memory_reserve_gb,
            census=not args.no_census,
        )
    except GenerationError as exc:
        logger.error("Generation failed. No launch files were written.\n%s", exc)
        return 1
    for path in result.paths:
        logger.info("Wrote %s", path)
    for item in result.diagnostics:
        logger.warning("%s", item.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
