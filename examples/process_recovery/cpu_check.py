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
"""Exercise torchrun, live store continuity and reverse Gloo transfer on loopback."""

from datetime import timedelta
import os
import signal
import subprocess
import sys
import uuid

import torch
import torch.distributed as dist
from torch.distributed.run import main

from external_static import register, start_store


def worker() -> None:
    """Rebuild a fresh Gloo group while keeping rank one's PID and tensors."""
    assert os.environ["TORCHELASTIC_USE_AGENT_STORE"] == "True"
    rank = int(os.environ["RANK"])
    assert rank == int(os.environ["EXPECTED_RANK"])
    store = dist.TCPStore("127.0.0.1", int(os.environ["MASTER_PORT"]), None, False, timedelta(seconds=80))
    state = torch.arange(8) + 42 if rank else torch.zeros(8, dtype=torch.long)
    if not os.getenv("REPLACEMENT"):
        dist.init_process_group("gloo", store=dist.PrefixStore("initial", store), rank=rank, world_size=2)
        dist.barrier()
        dist.destroy_process_group()
        store.set(f"original/{rank}", str(os.getpid()))
        if rank == 0:
            store.wait(["inject"])
            os.kill(os.getpid(), signal.SIGKILL)
            raise RuntimeError("original worker should exit by signal")
    store.wait(["fenced"])
    original_pid = int(store.get(f"original/{rank}"))
    assert (original_pid == os.getpid()) == (rank == 1)
    dist.init_process_group("gloo", store=dist.PrefixStore("replacement", store), rank=rank, world_size=2)
    dist.broadcast(state, src=1)
    torch.testing.assert_close(state, torch.arange(8) + 42)
    store.set(f"final/{rank}", str(os.getpid()))
    dist.destroy_process_group()


def check() -> None:
    """Kill agent zero and its worker, then start a fresh agent at index zero."""
    store = start_store("127.0.0.1", 0)
    job = uuid.uuid4().hex
    agents = []

    def launch(index: int, **kwargs: str) -> subprocess.Popen:
        env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(store.port), MINDX_TASK_ID=job,
                   TORCH_ELASTIC_WORKER_IDENTICAL="1", RANK=str(index), EXPECTED_RANK=str(index), **kwargs)
        cmd = [sys.executable, __file__, "agent", "--nnodes=2", "--nproc-per-node=1",
               "--rdzv-backend=external_static", f"--rdzv-endpoint=127.0.0.1:{store.port}",
               f"--rdzv-conf=rank={index}", f"--rdzv-id={job}", __file__, "worker"]
        proc = subprocess.Popen(cmd, env=env)
        agents.append(proc)
        return proc

    try:
        first = launch(0)
        healthy = launch(1)
        store.wait(["original/0", "original/1"], timedelta(seconds=80))
        first.kill()
        first.wait(timeout=10)
        store.set("inject", "1")
        store.set("fenced", "1")
        replacement = launch(0, REPLACEMENT="1")
        assert replacement.wait(timeout=100) == healthy.wait(timeout=20) == 0
        print("PASS", {key: store.get(key) for key in ("original/0", "original/1", "final/0", "final/1")})
    finally:
        for agent in agents:
            if agent.poll() is None:
                agent.terminate()
                agent.wait(timeout=30)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    elif sys.argv[1] == "agent":
        register()
        main(sys.argv[2:])
    else:
        worker()
