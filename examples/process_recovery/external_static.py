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
"""Fixed-size torchrun rendezvous with a per-job TCPStore outside all agents."""

from datetime import timedelta
import os

from torch.distributed import PrefixStore, TCPStore
from torch.distributed.elastic.rendezvous import (
    RendezvousInfo, RendezvousParameters, RendezvousStoreInfo, rendezvous_handler_registry,
)
from torch.distributed.elastic.rendezvous.static_tcp_rendezvous import StaticTCPRendezvous
from torch.distributed.elastic.rendezvous.utils import parse_rendezvous_endpoint


class ExternalStatic(StaticTCPRendezvous):
    """Use the original node index even when the replacement registers last."""

    def get_backend(self) -> str:
        """Match the name exposed by the rendezvous registry."""
        return "external_static"

    def next_rendezvous(self) -> RendezvousInfo:
        """Only the management process can own the server, including on the first launch."""
        if self._store is None:
            self._store = TCPStore(self.master_addr, self.master_port, None, False, self.timeout)
        return RendezvousInfo(
            PrefixStore(self.run_id, self._store), self.rank, self.world_size,
            RendezvousStoreInfo(self.master_addr, self.master_port),
        )


def create_handler(params: RendezvousParameters) -> ExternalStatic:
    """Validate torchrun's explicit rank against the logical TaskD Agent ID."""
    addr, port = parse_rendezvous_endpoint(params.endpoint, -1)
    rank = params.get_as_int("rank")
    if rank is None or not 0 <= rank < params.max_nodes or params.min_nodes != params.max_nodes:
        raise ValueError("external_static requires fixed node count and a valid --rdzv-conf=rank=N")
    if int(os.environ["RANK"]) != rank or os.environ["MINDX_TASK_ID"] != params.run_id:
        raise ValueError("TaskD agent identity and rendezvous identity disagree")
    if not 0 < port <= 65535 or (addr, port) != (os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])):
        raise ValueError("Use the same management host and store port on all nodes")
    return ExternalStatic(addr, port, rank, params.max_nodes, params.run_id, params.get_as_int("timeout", 120))


def register() -> None:
    """Register in the launcher process before parsing the torchrun command line."""
    rendezvous_handler_registry.register("external_static", create_handler)


def start_store(address: str, port: int) -> TCPStore:
    """Return a dedicated server whose lifetime is independent of the first agent."""
    return TCPStore(address, port, None, True, timedelta(seconds=120), wait_for_workers=False)
