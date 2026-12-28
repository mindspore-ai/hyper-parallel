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
"""Multi-card recipe generator.

Turns an AutoModels ``train.yaml`` and a card count into a
multi-card recipe, a launch script and a report::

    from hyper_parallel.auto_parallel.parallelize import parallelize

    result = parallelize("train.yaml", 8, out_dir="parallel_8cards", device="A2")
    print(result.paths[0])
"""

from hyper_parallel.auto_parallel.parallelize.diagnostics import Diagnostic, GenerationError
from hyper_parallel.auto_parallel.parallelize._runner import GenerationResult, parallelize
from hyper_parallel.auto_parallel.parallelize.prepare import Recipe, check_recipe, load_recipe
from hyper_parallel.auto_parallel.parallelize.search import Cluster, Strategy


__all__ = [
    "Cluster",
    "Diagnostic",
    "GenerationError",
    "GenerationResult",
    "Recipe",
    "Strategy",
    "check_recipe",
    "parallelize",
    "load_recipe",
]
