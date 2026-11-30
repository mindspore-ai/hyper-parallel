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
"""Borrow actual stage implementations in CPU-only transport/lifecycle test doubles."""
from collections import Counter
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

from hyper_parallel.distributed.expert_parallel.moonep.backends.collective.stage_operations import (
    DedupCollectiveStages,
    DenseCollectiveStages,
)
from hyper_parallel.distributed.expert_parallel.moonep.context_execution_service import MoonEPExecutionService


def bind_collective_stages(service: Any, executor: Any) -> None:
    """Keep original mocked transport boundaries while exercising the common Flow."""
    service.controlled_backward = False
    service.statistics = getattr(service, 'statistics', Counter())
    service.resources = SimpleNamespace(gradient_stream=Mock(return_value=None))
    old_prefetch = getattr(service, 'prefetch_previous', Mock())
    service.policy = SimpleNamespace(
        begin_backward_execution=lambda _service, _key: None,
        prefetch_previous=lambda _service, key: old_prefetch(key),
        retire_forward_resources_after_output=lambda *_args, **_kwargs: None,
    )
    service.stages = {
        executor.layer: (
            DenseCollectiveStages(executor, service.resources, service.statistics),
            DedupCollectiveStages(executor, service.resources, service.statistics),
        )
    }
    service.executors = [executor]
    service.prepare_backward_weight_access = MethodType(MoonEPExecutionService.prepare_backward_weight_access, service)
    service.execute_experts = MethodType(MoonEPExecutionService.execute_experts, service)
