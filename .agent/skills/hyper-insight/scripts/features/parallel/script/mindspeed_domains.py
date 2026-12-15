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
"""MindSpeed-MM-XY group construction, guarded by a complete observed fingerprint.

Source: megatron/core/parallel_state.py RankGenerator / initialize_model_parallel.
No torch import, no dependency on the model checkout at runtime. Numeric aliases
are used ONLY after all observed pre-extension memberships match construction
order and >=4 independent initialization families corroborate that order.
"""

import ast
from collections import defaultdict
from pathlib import Path
import re

FIELDS = {
    "TP": "tensor_model_parallel_size",
    "CP": "context_parallel_size",
    "EP": "expert_model_parallel_size",
    "DP": "data_parallel_size",
    "PP": "pipeline_model_parallel_size",
}
ARGUMENT = re.compile(r"^\s+(\w+)\s+\.{2,}\s+(.*?)\s*$")


def model_evidence(profiling, log_dir=None):
    """Collect configuration clues for the model layout."""
    path = (Path(log_dir) if log_dir else Path(profiling).parent / "run_log") / "worker_0.log"
    wanted = set(FIELDS.values()) | {
        "use_tp_pp_dp_mapping",
        "moe_tp_extend_ep",
        "moe_hierarchical_alltoallv",
        "num_layer_list",
        "num_layers",
        "recompute_num_layers",
        "recompute_method",
        "virtual_pipeline_model_parallel_size",
        "pipeline_model_parallel_split_rank",
        "reduce_recompute_for_last_chunk",
        "context_parallel_algo",
        "use_cp_send_recv_overlap",
    }
    values, sources, logged = {}, {}, {}
    if path.is_file():
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            match = ARGUMENT.match(line)
            if match and match[1] in wanted:
                key, raw = match.groups()
                try:
                    value = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    value = raw
                if key in values and values[key] != value:
                    values[key] = None
                else:
                    values[key] = value
                sources[key] = {"file": str(path), "line": number, "raw": raw}
            match = re.match(r"^.*?\ball_(\w+)_groups\s+(\[.*\])\s*$", line)
            if match:
                try:
                    logged[match[1]] = ast.literal_eval(match[2])
                except (ValueError, SyntaxError):
                    pass
    return {"values": values, "sources": sources, "logged_groups": logged, "log_file": str(path)}


def rank_groups(config, token, expert=False, independent=False):
    """Index communication group membership by rank."""
    tp, cp, dp, pp, ep = (int(config[k]) for k in ("TP", "CP", "DP", "PP", "EP"))
    order = config.get("order", "tp-cp-ep-dp-pp").lower()
    bypass = order == "tp-cp-ep-dp-pp"
    if expert and bypass:
        dp, cp = dp * cp, 1
    if not expert and bypass:
        ep = 1
    sizes = {"tp": tp, "pp": pp, "dp": dp, "ep": ep, "cp": cp}
    names = order.split("-")
    for name, size in sizes.items():
        if name not in names:
            if size != 1:
                raise ValueError("non-unit dimension omitted from rank order")
            names.append(name)
    if independent:
        if dp % ep:
            raise ValueError("expert degree does not divide expert data dimension")
        sizes["dp"] //= ep
    else:
        names.remove("ep")
    shape = [sizes[name] for name in names]
    world = tp * cp * dp * pp
    groups = defaultdict(list)
    selected = token.split("-")
    if any(name not in names for name in selected):
        raise ValueError("invalid selected dimensions")
    for rank in range(world):
        stride = 1
        coordinates = {}
        for name, size in zip(names, shape):
            coordinates[name] = rank // stride % size
            stride *= size
        fixed = tuple(coordinates[name] for name in reversed(names) if name not in selected)
        groups[fixed].append(rank)
    return [groups[key] for key in sorted(groups)]


def construction_schedule(config):
    """Reconstruct the domain creation order from parallel dimensions."""
    schedule = {}
    count = 0

    def add(family, domain, groups, gloo=False):
        nonlocal count
        for members in groups:
            schedule[str(count)] = {"family": family, "domain": domain, "members": list(members)}
            count += 2 if gloo else 1

    def base(token):
        return rank_groups(config, token)

    def expert(token):
        return rank_groups(config, token, True, True)

    add("dp", "DP", base("dp"), True)
    add("dp_cp", "DP-With-CP", base("dp-cp"), True)
    add("cp", "CP", base("cp"))
    add("mp", None, base("tp-pp"))
    add("tp", "TP", base("tp"))
    split = config.get("split_rank")
    for members in base("pp"):
        add("pp", "PP", [members], config.get("pp_gloo", False))
        embedding = list(
            dict.fromkeys([members[0], *([members[split]] if split is not None else []), members[-1]])
        )
        position = list(dict.fromkeys([members[0], *([members[split]] if split is not None else [])]))
        add("embedding", None, [embedding])
        add("position_embedding", None, [position])
    add("tp_dp_cp", None, base("tp-dp-cp"))
    add("tp_dp", None, base("tp-dp"))
    add("tp_cp", None, base("tp-cp"))
    add("mp_exp", None, expert("tp-ep-pp"))
    add("tp_exp", "TP-Extend-EP", expert("tp-ep"))
    add("ep", "EP", expert("ep"))
    add("dp_modulo_exp", "DP-Modulo-EP", expert("dp"), True)
    if config["CP"] > 1:
        add("dp_modulo_exp_cp", "DP-With-CP-Modulo-EP", expert("dp-cp"), True)
    else:
        for entry in schedule.values():
            if entry["domain"] == "DP-Modulo-EP":
                entry["domain_aliases"] = ["DP-With-CP-Modulo-EP"]
    world = config["TP"] * config["CP"] * config["DP"] * config["PP"]
    stride = world // config["PP"]
    # CP overlap/ring and hierarchical MoE may create additional groups here.
    # They must not invalidate the already corroborated core initialization.
    if not config.get("post_groups_possible", False) and (config["CP"] == 1 or config.get("pp_gloo")):
        add("pp_new_stream", "PP", [list(range(i, world, stride)) for i in range(stride)])
    return schedule, count


def _conflicting_logs(config, logs):
    """Conflicting logs."""
    return any((field in logs and logs[field] != config[key] for key, field in FIELDS.items()))


def _has_expert_layout(rows, world):
    """Has expert layout."""
    return any(
        (row["metadata"].get("distributed_args", {}).get("world_size", world) != world for row in rows)
    )


def _invalid_dimensions(values):
    """Invalid dimensions."""
    return any((not isinstance(v, int) or v <= 0 for v in values))


def initialization_roles(rows, profiling, evidence):
    """Infer roles from the observed initialization order."""
    del profiling

    def _configure_layout():
        mapping, audit = {}, {"status": "unavailable", "reason": "missing metadata/log layout evidence"}
        configurations = {
            tuple(row["metadata"].get("distributed_args", {}).get(field) for field in FIELDS.values())
            for row in rows
        }
        return audit, configurations, mapping

    audit, configurations, mapping = _configure_layout()
    if len(configurations) != 1:
        return mapping, audit
    values = next(iter(configurations))
    if _invalid_dimensions(values):
        return mapping, audit
    config = dict(zip(FIELDS, values))
    logs = evidence["values"]
    world = config["TP"] * config["CP"] * config["DP"] * config["PP"]
    if _has_expert_layout(rows, world):
        return {}, dict(audit, reason="world size conflicts with rank coordinate dimensions")
    if logs.get("use_tp_pp_dp_mapping") not in (True, False):
        return mapping, audit
    config["order"] = "tp-pp-dp" if logs["use_tp_pp_dp_mapping"] else "tp-cp-ep-dp-pp"
    config["split_rank"] = logs.get("pipeline_model_parallel_split_rank")
    config["post_groups_possible"] = config["CP"] > 1 or logs.get("moe_hierarchical_alltoallv") is not False
    if _conflicting_logs(config, logs):
        return {}, dict(audit, reason="metadata and logged parallel degrees conflict")
    matches = []
    for pp_gloo in (False, True):
        candidate = dict(config, pp_gloo=pp_gloo)
        if (
            pp_gloo
            and logs.get("context_parallel_algo") == "ulysses_cp_algo"
            and logs.get("use_cp_send_recv_overlap") is False
            and logs.get("moe_hierarchical_alltoallv") is False
        ):
            candidate["post_groups_possible"] = False
        try:
            schedule, limit = construction_schedule(candidate)
        except (ValueError, KeyError, IndexError):
            continue
        mapping, audit = match_schedule(rows, evidence, candidate, schedule, limit)
        if mapping:
            matches.append((mapping, audit))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return {}, {"status": "unavailable", "reason": "multiple initialization schedules match"}
    return {}, audit


def match_schedule(rows, evidence, config, schedule, limit):
    """Match observed groups against a candidate creation schedule."""
    audit = {"status": "unavailable"}
    mapping = {}
    families = set()
    checked = {}
    conflicts = []

    def _ambiguous():
        return conflicts or len(families) < 4 or not {"tp", "pp"} <= families

    def _collect_groups():
        nonlocal alias, entry, identity
        for identity, group in row["metadata"].get("parallel_group_info", {}).items():
            alias = str(group.get("group_name", ""))
            if not alias.isdigit() or int(alias) >= limit:
                continue
            entry = schedule.get(alias)
            if entry is None or list(map(int, group.get("global_ranks", []))) != entry["members"]:
                conflicts.append({"rank": row["rank"], "group_id": identity, "alias": alias})
                continue
            families.add(entry["family"])
            checked[identity] = (alias, entry)

    for row in rows:
        _collect_groups()
    if _ambiguous():
        return {}, dict(
            audit,
            reason="initialization fingerprint not uniquely corroborated",
            conflicts=conflicts,
            families=sorted(families),
        )
    # Printed membership lists corroborate the coordinate generator independently.
    for key, family in [
        ("tp", "tp"),
        ("pp", "pp"),
        ("cp", "cp"),
        ("ep", "ep"),
        ("dp", "dp"),
        ("dp_with_cp", "dp_cp"),
        ("tp_extend_ep", "tp_exp"),
        ("dp_modulo_ep", "dp_modulo_exp"),
    ]:
        actual = evidence["logged_groups"].get(key)
        expected = [entry["members"] for entry in schedule.values() if entry["family"] == family]
        if actual is not None and actual != expected:
            return {}, dict(
                audit, reason="printed group layout conflicts with initialization schedule", family=family
            )
    for identity, (alias, entry) in checked.items():
        if entry["domain"]:
            mapping[identity] = {
                **entry,
                "alias": alias,
                "reason": "MindSpeed initialize_model_parallel full observed alias/member/order fingerprint; "
                + entry["family"],
            }
    return mapping, {
        "status": "verified",
        "config": config,
        "matched_groups": len(checked),
        "families": sorted(families),
        "log_file": evidence["log_file"],
        "roles": mapping,
    }
