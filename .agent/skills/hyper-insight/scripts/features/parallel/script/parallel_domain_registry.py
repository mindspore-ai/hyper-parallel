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
"""Feature-2 canonical communication identities; equal membership is not identity."""

BASE_DOMAINS = ("PP", "DP", "EP", "CP", "TP", "GLOBAL")
EXTENDED_DOMAINS = (
    "TP-Extend-EP",
    "DP-Modulo-EP",
    "DP-With-CP",
    "DP-With-CP-Modulo-EP",
    "CP-Shard",
    "TP-EP",
    "DP-Replica",
)
DOMAINS = BASE_DOMAINS + EXTENDED_DOMAINS
STAGE_DOMAINS = ("DP", "EP", "CP", "TP") + EXTENDED_DOMAINS
SEMANTIC_EXTENSIONS = {
    "tp_exp": "TP-Extend-EP",
    "tp_ep": "TP-Extend-EP",
    "tp-ep": "TP-Extend-EP",
    "tensor_and_expert_parallel": "TP-Extend-EP",
    "tp_extend_ep": "TP-Extend-EP",
    "dp_modulo_exp": "DP-Modulo-EP",
    "dp_modulo_ep": "DP-Modulo-EP",
    "dp_cp": "DP-With-CP",
    "dp-cp": "DP-With-CP",
    "dp_with_cp": "DP-With-CP",
    "dp_modulo_exp_cp": "DP-With-CP-Modulo-EP",
    "dp_modulo_ep_cp": "DP-With-CP-Modulo-EP",
    "dp_with_cp_modulo_ep": "DP-With-CP-Modulo-EP",
    **{name.casefold(): name for name in EXTENDED_DOMAINS},
}
