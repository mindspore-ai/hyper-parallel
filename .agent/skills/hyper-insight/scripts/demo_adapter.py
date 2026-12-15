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
"""Compatibility with the audited single-packed-sequence reference network."""

import ast
import re


def _missing_schedule_inputs(external, profile):
    """Missing schedule inputs."""
    return not external.get("schedule") or not profile.get("dp_size") or (not profile.get("MBN"))


def _missing_packed_inputs(network):
    """Missing packed inputs."""
    return not all(
        (
            anchor in network
            for anchor in (
                "self.batches = [Batch(groups, micro) for micro in range(",
                "batch = self.batches[self.micro_index]",
                "sample(",
                "self.tokens = torch.tensor(tokens[local]",
            )
        )
    )


def xy_exchange(trees, result):
    """Identify exchange operations in the training AST."""
    if not {"model.py", "runtime.py"} <= trees.keys():
        return
    calls = [
        node
        for node in ast.walk(trees["model.py"])
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "all_to_all"
    ]
    if len(calls) != 2 or not all(
        node.args and ast.unparse(node.args[0]) == "batch.mesh.ep" for node in calls
    ):
        return
    if "self.ep = parallel.get_expert_model_parallel_group()" not in ast.unparse(trees["runtime.py"]):
        return
    groups = result.get("log_groups", {})
    if not groups:
        return
    result["model_adapter"] = "xy-packed-demo"
    result["external"]["exchange_group"] = "EP"


def packed_demo(trees, result):
    """Validate packed training layout and schedule evidence."""
    if not {"network.py", "plan.py", "train.py"} <= trees.keys():
        return
    network = ast.unparse(trees["network.py"])
    plan = ast.unparse(trees["plan.py"])
    external = result["external"]
    profile = result["profile"]
    if _missing_packed_inputs(network):
        return
    lengths = {int(value) for value in re.findall(r"assert tokens\.size == (\d+)", plan)}
    if len(lengths) != 1 or "np.concatenate(field)" not in plan:
        return
    if _missing_schedule_inputs(external, profile):
        return
    result["model_adapter"] = "packed-demo"
    for key, value in {
        "MBS": 1,
        "GBS": profile["dp_size"] * profile["MBN"],
        "packed_length": lengths.pop(),
    }.items():
        if key in external and external[key] != value:
            raise ValueError("打包序列和启动参数冲突：" + key)
        external[key] = value
    for node in ast.walk(trees["network.py"]):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = ast.unparse(node.func)
        if name == "Exchange.apply" and ast.unparse(node.args[-1]) == "batch.ep":
            external["exchange_group"] = "EP"
        if name == "layers" and isinstance(node.args[0], ast.Constant) and node.args[0].value in ("A", "B"):
            external["model_variant"] = node.args[0].value
