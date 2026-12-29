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
"""Report NUMA memory availability or monitor CPU affinity for a running training worker."""

import argparse
import logging
import math
import signal
from pathlib import Path
from threading import Event

from .host_affinity_configuration import affinity_from_env
from .numa_memory_statistics import memory_snapshot
from .thread_affinity_repair import NativeCpuAffinityRepair
from .linux_worker_threads import Task
from .cpu_numa_topology import parse_cpus


def main() -> None:
    """Inspect memory availability or run a foreground controller for one worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, help="training worker PID, not the launcher")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--memory-report", action="store_true", help="report free memory and large blocks per NUMA node")
    mode.add_argument("--repair-l3", action="store_true", help="narrow each active thread to one local L3 group")
    mode.add_argument("--repair-numa", action="store_true", help="keep active threads within a single-NUMA native rank")
    mode.add_argument("--repair-active", action="store_true", help="repair active out-of-domain threads")
    mode.add_argument("--repair", action="store_true", help="keep threads within the native TorchNPU rank mask")
    parser.add_argument("--interval", type=float, help="seconds between samples (default 2)")
    parser.add_argument("--dry-run", action="store_true", help="validate and print CPU ranges without writing affinity")
    args = parser.parse_args()
    if args.memory_report:
        if args.pid is not None or args.dry_run or args.interval is not None:
            parser.error("--memory-report is a standalone read-only command")
        try:
            online = Path("/sys/devices/system/node/online").read_text().strip()
            for node in sorted(parse_cpus(online)):
                print(memory_snapshot(node))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return
    if args.interval is None:
        args.interval = 2.0
    if args.pid is None or args.pid <= 0 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("PID and interval must be positive")
    logging.basicConfig(level=logging.INFO)
    target = Task.read(args.pid, args.pid)
    raw = Path(f"/proc/{args.pid}/environ").read_bytes().decode(errors="replace")
    env = dict(entry.split("=", 1) for entry in raw.split("\0") if "=" in entry)
    try:
        trainer_mode = affinity_from_env(env).cpu_mode
    except ValueError as error:
        parser.error(str(error))
    if trainer_mode is not None and not args.dry_run:
        parser.error("target already configured for Trainer affinity repair")
    if not NativeCpuAffinityRepair.supported(env.get("CPU_AFFINITY_CONF", "")):
        parser.error("repair requires CPU_AFFINITY_CONF=1 and does not manage child processes")
    controller = NativeCpuAffinityRepair(
        args.pid, active_only=args.repair_active, numa=args.repair_numa, l3=args.repair_l3
    )
    ranges = controller.inspect_ranges() if args.repair_l3 else (controller.inspect_domain(),)
    if len(ranges) > 1:
        layout = f"native CPU affinity repair L3 rank slices={[sorted(part) for part in ranges]}"
    elif ranges[0]:
        layout = f"native CPU affinity repair cpus={sorted(ranges[0])}"
    else:
        layout = "waiting for native CPU mask"
    if Task.read(args.pid, args.pid) != target:
        parser.error("target changed during validation")
    print(f"PID {args.pid} {layout}", flush=True)
    if args.dry_run:
        return
    stop = Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        while not stop.is_set():
            controller.step()
            stop.wait(args.interval)
    except (FileNotFoundError, ProcessLookupError):
        if Path(f"/proc/{args.pid}").exists():
            raise
    finally:
        controller.close()


if __name__ == "__main__":
    main()
