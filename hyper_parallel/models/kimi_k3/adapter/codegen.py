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
"""Code generation compatibility owned by the Kimi model families."""

from hyper_parallel.models.kimi_k3.source_compat import prepare_model_import as prepare_runtime_model_import


def prepare_model_import() -> None:
    """Share the runtime compatibility for the pinned Kimi source model."""
    prepare_runtime_model_import()


__all__ = ["prepare_model_import"]
