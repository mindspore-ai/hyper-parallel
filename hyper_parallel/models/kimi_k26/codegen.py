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
"""Compatibility for K2.6 sources that import OutputRecorder from its former location."""

from transformers.utils import generic

if hasattr(generic, "OutputRecorder"):
    _OUTPUT_RECORDER = generic.OutputRecorder
else:
    from transformers.utils.output_capturing import OutputRecorder as _OUTPUT_RECORDER


def prepare_model_import() -> None:
    """Expose the Transformers descriptor before Codegen imports legacy K2.6 source."""
    if not hasattr(generic, "OutputRecorder"):
        generic.OutputRecorder = _OUTPUT_RECORDER
