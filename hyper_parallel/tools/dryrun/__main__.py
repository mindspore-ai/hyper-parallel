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
"""CLI entry point: ``python -m hyper_parallel.tools.dryrun <recipe.yaml>``.

Both simulation levels use the same plain python launch and the same
``dry_run`` block (``level``, ``rank_id``, ``world_size``). The recipe's
``dry_run`` block is the switch; there is no separate torchrun flow.
"""


def main() -> None:
    """Run the simulation selected by the recipe's ``dry_run`` block.

    Raises:
        ValueError: The recipe has no ``dry_run`` block, so there is nothing
            to simulate.
    """
    # pylint: disable=import-outside-toplevel
    from hyper_parallel.tools.dryrun import run_dry_run
    from hyper_parallel.trainer.config.parser import parse_training_args_with_overrides

    config, overrides = parse_training_args_with_overrides()
    if getattr(config, "dry_run", None) is None:
        raise ValueError(
            "recipe has no dry_run block: add dry_run: {} (level 1, rank 0, "
            "world size 8 by default) to simulate, or run the real training "
            "entry point"
        )
    run_dry_run(config, overrides)


if __name__ == "__main__":
    main()
