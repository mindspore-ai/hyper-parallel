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
"""
HyperParallel Graph Mode - Graph-mode architecture for HyperParallel

Graph-mode architecture for automatic parallelization.

Core Features:
- Users write model code + parallel configuration
- Framework automatically handles all parallel logic
- Graph capture → Parallel partitioning → Communication-compute overlap → Execution

Usage Example:
    from hyper_parallel.compile import GraphCompiler, PassConfig

    # Create model
    model = Llama3ForCausalLM(config)

    # Configure parallelism
    pass_config = PassConfig(enable_overlap=True)

    # Compile + forward_backward only (no optimizer / training loop); model
    # inputs travel as kwargs, forwarded to train_fn(model, **inputs):
    compiler = GraphCompiler(model, train_fn, pass_config)
    compiler.compile(input_ids=input_ids, labels=labels)
    loss = compiler.forward_backward(input_ids=input_ids, labels=labels)  # grads -> param.grad
"""

from .compiler import GraphCompiler

from .pass_config import PassConfig

__all__ = [
    "PassConfig",
    "GraphCompiler",
]
