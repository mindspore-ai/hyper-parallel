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
"""Domain and direct-stack evidence for a single, non-additive communication purpose."""

import re


RULES = [
    (
        ("PP",),
        "send|recv|receive",
        "p2p_communication|pipeline_parallel|send_fwd|recv_bwd",
        "PP 激活或梯度传递",
    ),
    (("CP-Shard",), "allgather|reducescatter", "fully_shard/", "分片框架（稠密/专家未细分）"),
    (("DP-Replica",), "allreduce", "issue_async_allreduce", "分片框架复制同步"),
    (
        ("TP", "TP-EP"),
        "allgather|reducescatter|allreduce",
        "tensor_parallel/(mappings|layers|cross_entropy)",
        "TP 张量同步",
    ),
    (
        ("CP", "CP-Shard"),
        "allgather|allreduce|alltoall|send|recv",
        "context_parallel|ring_attention|ulysses",
        "CP 上下文交换",
    ),
    (("EP", "TP-EP"), "alltoall", "token_dispatcher|moe_layer|demo\\.(dispatch|combine)", "EP 交换"),
    (
        ("DP", "DP-With-CP", "DP-Modulo-EP", "DP-With-CP-Modulo-EP"),
        "reducescatter|allreduce",
        "grad_sync|param_and_grad_buffer|finalize_model_grads",
        "数据并行梯度同步",
    ),
    (
        ("DP", "DP-With-CP", "DP-Modulo-EP", "DP-With-CP-Modulo-EP"),
        "allgather",
        "param_sync|param_and_grad_buffer|distrib_optimizer",
        "分布式优化器参数聚合",
    ),
]


def _is_collective(domain, event, op):
    """Is collective."""
    return (
        domain == "PP"
        and "batchsendrecv" in op
        and event.get("transfers")
        and all(
            (
                edge.get("source_region_id")
                and edge.get("target_region_id")
                and (edge.get("receive_call") is not None)
                for edge in event["transfers"]
            )
        )
    )


def classify_call(event, frames, external):
    """Classify a collective using call frames and external evidence."""
    op = event["name"].lower().split("__")[0].replace("_", "")
    domain = event["domain"]
    stack = "\n".join(frames).replace("\\", "/").lower()
    if _is_collective(domain, event, op):
        return "PP 激活或梯度传递", "实采批量通信与双端调度调用、微批和相邻 Stage 一致"
    if domain == "EP" and "alltoall" in op and external.get("exchange_group") == "EP":
        return "EP 交换", "已核验 EP 通信域 + AllToAll + 同次模型源码与逐卡日志；未区分分发与合并"
    matches = {
        purpose: pattern
        for domains, family, pattern, purpose in RULES
        if domain in domains and re.search(family, op) and re.search(pattern, stack)
    }
    if len(matches) == 1:
        purpose, pattern = next(iter(matches.items()))
        return purpose, f"Profiling: {domain} + {op} + {pattern}"
    if len(matches) > 1:
        return "用途未确认", "多个调用栈规则冲突"
    if (
        domain == "TP-EP"
        and "alltoall" in op
        and "network.py(" in stack
        and external.get("exchange_group") == "EP"
    ):
        return "EP 交换", "Profiling 调用栈 + 已校验模型源码 Exchange.apply(..., batch.ep)"
    return "用途未确认", "通信组、算子或直接调用栈证据不足"
