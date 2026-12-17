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
"""Opt-in diagnostic output for test evidence collection.

Tests must not call ``print`` directly. Route diagnostics through :func:`emit`
so that routine local runs stay quiet while debugging or remote acceptance runs
(``HP_TEST_EVIDENCE=1``) produce stable, greppable lines. The switch only gates
output: assertions, numerics and rank logic are identical in both modes.
"""
import os

EVIDENCE_ENV = "HP_TEST_EVIDENCE"


def evidence_enabled() -> bool:
    """Return True when evidence output was requested.

    Returns:
        bool: True when ``HP_TEST_EVIDENCE`` is set to ``1``.
    """
    return os.environ.get(EVIDENCE_ENV, "0") == "1"


def emit(tag: str, **fields: object) -> None:
    """Print one ``[tag] key=value ...`` line when evidence output is enabled.

    Args:
        tag: Line tag, for example ``"evidence"``, ``"route"`` or ``"kernel"``.
        **fields: Key/value pairs in the order they should appear; values are
            rendered with ``str``.
    """
    if not evidence_enabled():
        return
    body = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{tag}] {body}", flush=True)


def emit_line(body: str) -> None:
    """Print one already formatted diagnostic line when evidence output is enabled.

    Use for lines migrated from ``print`` where the ``[tag] key=value ...`` body
    is built inline; new code should prefer :func:`emit`.

    Args:
        body: Complete line, for example ``"[evidence] case=T2.0 rank=0"``.
    """
    if not evidence_enabled():
        return
    print(body, flush=True)
