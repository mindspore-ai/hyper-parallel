# Copyright 2026 HyperInsight contributors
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
"""Small, independent log/metadata guard for sequential micro numbering."""

from importlib import import_module
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[3]))
training_log_module = import_module("training_log")
resolve_training = training_log_module.resolve_training
ARGUMENT = training_log_module.TRAINING_ARGUMENT


def micro_configuration(profiling, ranks, log_dir=None, training=None):
    """Resolve the recorded microbatch dimensions."""
    training = training or resolve_training(ranks, log_dir or Path(profiling).parent / "run_log")
    summary = training["summary"]
    result = {
        "expected_mbn": summary["MBN"],
        "warnings": training["warnings"],
        "sources": [
            source
            for source in training["sources"]
            if source["type"] in ("run_log_argument", "trace_micro_pairs", "verified_training_source")
        ],
    }
    if summary["MBN"] is not None:
        result.update(GBS=summary["GBS"], MBS=summary["MBS"], DP=summary["DP"], formula="GBS/(DP*MBS)")
        if any(source["type"] == "trace_micro_pairs" for source in result["sources"]):
            result["formula"] = "逐卡每步成对的 forward/backward 显式编号或非交错调度调用"
    return result
