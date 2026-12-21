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
"""Dry-run (simulation) runner.

One command, one added argument::

    python -m scripts.train_lm recipe.yaml --dry_run.rank_id=32

That is the real single-process launch with one argument appended; an empty
``dry_run`` block defaults to level 1, rank 0 and world size 8. The training
entry points (``scripts/train_lm.py`` and the examples) hand a resolved
``dry_run`` block to :func:`run_dry_run`, which runs the real code path of
``rank_id`` with fake collectives and real compute, refusing a launch that
started several processes.

The package assembles, it does not re-implement training: process-group
construction, mesh and shard layout, the trainer loop, callbacks and the
optimizer are the real ones. Peer-dependent steps are patched only for the
duration of the run (see :mod:`hyper_parallel.tools.dryrun.runtime_patches`).
"""

from hyper_parallel.tools.dryrun.runner import run_dry_run

__all__ = ["run_dry_run"]
