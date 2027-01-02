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
"""The boundary between model-owned feature extraction and the LEGO scheduler."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

from torch import Tensor


Microbatch = Mapping[str, Any]
StageOutputs = Mapping[str, Tensor]
StageInputs = Mapping[str, StageOutputs]
StageForward = Callable[[Sequence[Microbatch], Sequence[StageInputs]], Sequence[StageOutputs]]


@dataclass(frozen=True)
class LegoStage:
    """One grouped call returns a named tensor mapping per input, including empty samples.

    The adapter owns packing, differentiable communication and splitting. Inputs
    are read-only. Detach only intentionally nondifferentiable outputs.
    A frozen stage may need to propagate gradients to trainable inputs.
    Each differentiable output needs a path to the objective.
    """

    name: str
    forward: StageForward
    inputs: tuple[str, ...] = ()
    # Complete parameter subtrees used by this stage, relative to the model root.
    # Unspecified ownership keeps whole-model FSDP for custom adapters.
    module_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class LegoAdapter:
    """Bind built modules without registering or copying any of their parameters.

    build_decoder_inputs returns decoder kwargs for an existing model call. By default all
    terminal stages feed the decoder. Explicit inputs also permit skip edges.
    Set supports_encoder_parallel only when the adapter handles transported, sharded media.
    """

    stages: tuple[LegoStage, ...]
    build_decoder_inputs: Callable[[Microbatch, StageInputs], dict[str, Any]]
    decoder_inputs: Optional[tuple[str, ...]] = None
    supports_encoder_parallel: bool = False
    # An independently wrapped decoder uses this entry point with build_decoder_inputs.
    decoder_forward: Optional[Callable[..., Any]] = None
