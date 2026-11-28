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
"""Split the Jenkins CPU unit tests into two pytest sessions.

The ``pytest_cmdline_main`` hook in ``conftest.py`` calls ``run_full_gate``.
One child runs the serial paths to completion, then a second child uses
pytest-xdist to distribute the remaining files. Both inherit the gate environment.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import pytest


SUITE = Path(__file__).resolve().parent
# These tests showed failures when distributed across workers. Use the same paths
# to select the serial tests and to exclude them from the parallel run.
SERIAL_PATHS = (
    "auto_models",
    "auto_parallel/hyper_offload/runtime/test_residency.py",
    "models/deepseek_v41/adapter/validation/test_cropped_model.py",
)
PHASE = "HYPER_PARALLEL_UT_PHASE"


def is_gate() -> bool:
    """Recognize Jenkins even when only the packaged test directory identifies the executor."""
    return bool(os.environ.get("JENKINS_URL")) or SUITE.parent.parts[-2:] == ("testcases", "tests")


def _cpu_limits() -> dict:
    """Report which logical CPUs can run pytest and how much CPU time its cgroup permits.

    These values describe the executor in timing logs. The xdist worker count is
    set separately in the parallel pytest command.
    """
    status = Path("/proc/self/status")
    if not status.is_file():
        return {"system_cpu_count": os.cpu_count()}
    affinity = next(row.split()[1] for row in status.read_text(encoding="utf-8").splitlines()
                    if row.startswith("Cpus_allowed_list:"))
    ranges = [list(map(int, span.split("-"))) for span in affinity.split(",")]
    count = sum(span[-1] - span[0] + 1 for span in ranges)
    return {"affinity_count": count, "affinity": affinity, "quotas": _cgroup_quotas()}


def _cgroup_quotas() -> dict:
    """Locate the process CPU controllers in v1 or unified cgroup mounts."""
    groups = {}
    for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
        _, controllers, path = line.split(":", 2)
        groups.update(dict.fromkeys(controllers.split(","), Path(path)))
    quotas = {}
    for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
        fields, spec = line.split(" - ", 1)
        filesystem, _, opts = spec.split()
        unified = filesystem == "cgroup2"
        if not unified and not (filesystem == "cgroup" and "cpu" in opts.split(",")):
            continue
        root, mount = map(Path, fields.split()[3:5])
        member = groups.get("" if unified else "cpu")
        if member is None:
            continue
        # Membership and the mount root can use different cgroup namespaces.
        # In that case the mount itself is the first limit visible to the process.
        current = mount / member.relative_to(root) if member.is_relative_to(root) else mount
        quotas.update(_ancestor_quotas(current, mount, unified))
    return quotas


def _ancestor_quotas(current: Path, mount: Path, unified: bool) -> dict:
    """Collect quota and period up to the mount root, since a parent may impose a tighter limit."""
    quotas = {}
    while current.is_relative_to(mount):
        quota_file = current / ("cpu.max" if unified else "cpu.cfs_quota_us")
        if quota_file.is_file():
            raw = quota_file.read_text(encoding="utf-8").strip()
            if not unified:
                raw += " " + (current / "cpu.cfs_period_us").read_text(encoding="utf-8").strip()
            quotas[str(quota_file)] = raw
        if current == mount:
            break
        current = current.parent
    return quotas


def coverage_details() -> dict:
    """Describe coverage in the calling process for the gate log.

    Returns:
        A mapping with an ``active`` flag and, when a collector is running, its
        source selection, branch setting and data-file setting. Each xdist worker
        reports its own collector through the hooks in ``conftest.py``.
    """
    try:
        cov = import_module("coverage").Coverage.current()
    except ModuleNotFoundError:
        cov = None
    if cov is None:
        return {"active": False}
    return {"active": True, "source": cov.get_option("run:source"), "branch": cov.get_option("run:branch"),
            "data_file": cov.get_option("run:data_file")}


def _merge_junit(paths: list[Path], output: Path) -> None:
    """Combine both phases' test suites at the JUnit path Jenkins expects.

    Each phase writes a temporary report so the second pytest session cannot
    overwrite the first phase's results.
    """
    suites = ElementTree.Element("testsuites", name="pytest tests")
    for path in paths:
        document = ElementTree.parse(path).getroot()
        suites.extend(list(document) if document.tag == "testsuites" else [document])
    output.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.ElementTree(suites).write(output, encoding="utf-8", xml_declaration=True)


def _run_phases(config: pytest.Config, args: list[str], index: int, directory: Path) -> int:
    """Run both file partitions in order, preserving the original pytest options.

    Args:
        config: Outer pytest configuration providing the JUnit and pytest-cov options.
        args: Arguments passed directly to the outer pytest invocation.
        index: Position of the UT directory in ``args``, replaced for the serial phase.
        directory: Temporary directory for the two JUnit reports, when requested.

    Returns:
        Zero if both phases pass, or one if either reports test failures. A serial
        test failure still allows the parallel phase to run. An interrupt or
        other runner error returns its exit status immediately.
    """
    junit = config.getoption("xmlpath", default=None)
    xml_paths = []
    result = 0
    started = time.monotonic()
    for phase in ("serial", "parallel"):
        child = args.copy()
        if phase == "serial":
            child[index:index + 1] = [str(SUITE / path) for path in SERIAL_PATHS]
        else:
            child.extend(["-n", "4", "--dist=loadfile", *(f"--ignore={SUITE / path}" for path in SERIAL_PATHS)])
        if phase == "parallel" and config.getoption("cov_source", default=None):
            # A fresh pytest-cov session would otherwise replace the serial phase's data.
            child.append("--cov-append")
        if junit:
            xml_paths.append(directory / f"{phase}.xml")
            child.append(f"--junitxml={xml_paths[-1]}")
        print(f"UT_PHASE_START {phase}", flush=True)
        before = time.monotonic()
        completed = subprocess.run([sys.executable, "-m", "pytest", *child], env={**os.environ, PHASE: phase},
                                   check=False)
        print(f"UT_PHASE_END {phase} exit={completed.returncode} wall_s={time.monotonic() - before:.3f}", flush=True)
        if completed.returncode not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            # subprocess represents termination by a signal as a negative number.
            return completed.returncode if completed.returncode > 0 else 128 - completed.returncode
        result = max(result, completed.returncode)
    if junit:
        _merge_junit(xml_paths, Path(junit))
    print(f"UT_HYBRID_WALL {time.monotonic() - started:.3f}", flush=True)
    return result


def run_full_gate(config: pytest.Config) -> int | None:
    """Dispatch only an unsharded full-UT invocation in the Jenkins environment.

    Args:
        config: Configuration passed by ``pytest_cmdline_main``. Its parsed targets
            and options determine whether this is an explicit full-suite run.

    Returns:
        None lets pytest continue with its default command handler. An integer
        completes the outer invocation with the result of the child sessions.
    """
    # Each child loads the suite's conftest.py again. The inherited phase lets it collect
    # and run its assigned tests without launching another pair of subprocesses.
    if os.environ.get(PHASE) or not is_gate() or config.option.collectonly or len(config.args) != 1:
        return None
    if Path(config.args[0]).resolve() != SUITE or config.getoption("numprocesses", default=0):
        return None
    # config.args contains collection targets. The original argument list also
    # carries options such as -v and --junitxml that each child needs to receive.
    args = list(map(str, config.invocation_params.args))
    index = next((i for i, arg in enumerate(args) if not arg.startswith("-") and Path(arg).resolve() == SUITE), None)
    if index is None:
        return None
    print("UT_CPU", json.dumps(_cpu_limits()), flush=True)
    print("UT_COVERAGE controller", json.dumps(coverage_details()), flush=True)
    with TemporaryDirectory(prefix="hp-ut-reports-") as temporary:
        return _run_phases(config, args, index, Path(temporary))
