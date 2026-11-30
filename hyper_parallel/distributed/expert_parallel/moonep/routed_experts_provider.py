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
"""Optional provider portal; importing plain collective never imports HyperMulticore."""
from importlib import import_module
from typing import Any


def __getattr__(name: str) -> Any:
    """Resolve a public physical-stage capability only when the backend needs it."""
    return getattr(import_module("hyper_multicore.routed_experts"), name)
