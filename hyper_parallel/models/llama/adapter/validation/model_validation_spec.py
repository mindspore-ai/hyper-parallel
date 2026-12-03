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


"""Native HF materialization and runtime evidence contracts."""
import json
import subprocess
import sys
from typing import Any

from hyper_parallel.models.validation_spec import (
    CheckpointValidationSpec,
    DataValidationSpec,
    ModelValidationSpec,
    ModuleParityCase,
    ParameterProbeSpec,
)


def _native_materialization_parity(context: Any) -> dict[str, Any]:
    """Compare independently loaded native HF and actual repository model state."""
    output = context.evidence_store.path("module_parity/native_materialization/native_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    is_production_dtype = context.dtype == "bfloat16"
    command = [
        sys.executable,
        "-m",
        "hyper_parallel.models.llama.adapter.validation.native_parity",
        "--model-dir",
        str(context.manifest.model_path),
        "--dtype",
        context.dtype,
        "--seq-len",
        "4096" if is_production_dtype else "16",
        "--batch-size",
        "9" if is_production_dtype else "1",
        "--output",
        str(output),
    ]
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    report = json.loads(output.read_text()) if output.is_file() else {}
    passed = process.returncode == 0 and report.get("status") == "PASS"
    return {
        "case": "native_materialization",
        "status": "PASS" if passed else "FAIL",
        "command": command,
        "report": str(output),
        "observations": [
            {"name": "native_parameters", "status": report.get("status"), "details": report.get("parameters")},
            {"name": "native_buffers", "status": report.get("status"), "details": report.get("buffers")},
            {
                "name": "native_logits",
                "status": report.get("status"),
                "max_abs_errors": {"logits": report.get("logits", {}).get("max_abs_diff", float("inf"))},
            },
        ],
        "stdout": process.stdout[-4000:],
        "stderr": process.stderr[-4000:],
        "scope": "complete released parameters and buffers; native forward; backward unchanged HF modules",
    }


def get_validation_spec() -> ModelValidationSpec:
    """Declare independent native parity and strict distributed runtime probes."""
    return ModelValidationSpec(
        module_cases=(
            ModuleParityCase(
                name="native_materialization",
                candidate_selector="<root>",
                execution="isolated_process",
                isolated_runner=_native_materialization_parity,
                required_dtypes=("float32", "bfloat16"),
            ),
        ),
        parameter_probes=(
            ParameterProbeSpec(match="model.norm.weight"),
            ParameterProbeSpec(match="model.layers.0.input_layernorm.weight"),
            ParameterProbeSpec(match="model.layers.0.self_attn.q_proj.weight"),
        ),
        data=DataValidationSpec(required_forward_fields=("input_ids",)),
        checkpoint=CheckpointValidationSpec(),
    )
