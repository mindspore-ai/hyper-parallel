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
"""Run TaskD, its MindIO controller and a dedicated store outside the worker allocation."""

import os
import threading

from taskd.api.taskd_manager_api import init_taskd_manager, start_taskd_manager
from taskd.python.framework.common.type import DEFAULT_PROXY_UPSTREAMPORT

from external_static import start_store


def serve() -> None:
    """Start one management instance per job with the configured ClusterD endpoint."""
    nodes = int(os.environ["NNODES"])
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    if min(nodes, local_size) <= 0 or nodes * local_size != int(os.environ["WORLD_SIZE"]):
        raise ValueError("Training world must match the fixed worker topology")
    if os.environ["POD_IP"] != os.environ["MASTER_ADDR"]:
        raise ValueError("The external manager and store must share the advertised address")
    if os.environ.get("PROCESS_RECOVER") != "on" or not os.environ.get("MINDX_SERVER_IP"):
        raise ValueError("Enable process recovery and configure the upstream ClusterD address")
    store_port, controller_port = int(os.environ["MASTER_PORT"]), int(os.environ["TTP_PORT"])
    ports = {store_port, controller_port, int(DEFAULT_PROXY_UPSTREAMPORT)}
    if len(ports) != 3 or not all(0 < port <= 65535 for port in ports):
        raise ValueError("Expected distinct valid store, controller and TaskD ports")
    job_id = os.environ["MINDX_TASK_ID"]
    store = start_store(os.environ["MASTER_ADDR"], store_port)
    store.set("control_pid", str(os.getpid()))
    if not init_taskd_manager({"job_id": job_id, "node_nums": nodes, "proc_per_node": local_size, "cluster_infos": []}):
        raise RuntimeError("TaskD Manager initialization failed")
    if not start_taskd_manager():
        raise RuntimeError("TaskD Manager failed to start")
    # Keep the server handle alive for every generation of workers.
    threading.Event().wait()


if __name__ == "__main__":
    serve()
