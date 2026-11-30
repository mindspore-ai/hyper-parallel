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
"""Build a real module hook owner around isolated lifecycle test doubles."""
import inspect
from typing import Any
from types import MethodType, SimpleNamespace

from torch import nn

from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.distributed.expert_parallel.moonep.context_execution_service import MoonEPExecutionService


def make_module_hook_owner(binding: Any, runtime: Any) -> MoonEPGroupedExperts:
    """Exercise the module's actual methods without constructing device resources."""
    owner = MoonEPGroupedExperts.__new__(MoonEPGroupedExperts)
    nn.Module.__init__(owner)
    owner.execution_binding = binding
    owner.execution_backend = "collective_managed"
    owner.fsdp_lifecycle_hooks_enabled = True
    owner._runtime_closed = False
    owner._moonep_gradient_pending = []
    owner._moonep_parameter_layout = None
    owner.ep_context = SimpleNamespace(execution_service=runtime)
    source = getattr(binding, "owner", None)
    owner.hsdp_scheduler = getattr(source, "hsdp_scheduler", None)
    owner._fsdp_forward_signature = inspect.signature(getattr(source, "forward", owner.forward))
    if not hasattr(runtime, "capture_fsdp_forward_inputs"):
        runtime.capture_fsdp_forward_inputs = MethodType(MoonEPExecutionService.capture_fsdp_forward_inputs, runtime)
    return owner
