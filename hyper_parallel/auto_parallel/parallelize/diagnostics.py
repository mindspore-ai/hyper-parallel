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
"""What the generator reports about a recipe, a strategy or an output."""

from dataclasses import dataclass
from typing import List, Literal, Sequence


Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Diagnostic:
    """One problem or note the generator found.

    Args:
        severity: ``"error"`` stops the generation and leaves no runnable
            file behind; ``"warning"`` is reported and generation continues.
        field: Dotted path of the yaml field the diagnostic is about, empty
            where it is about no single field.
        message: What the generator found.
        fix: What the user can change to resolve it.
    """

    severity: Severity
    field: str
    message: str
    fix: str

    def render(self) -> str:
        """Return the diagnostic as the lines a user reads.

        Returns:
            The severity with the field and the message, then the fix.
        """
        where = f" [{self.field}]" if self.field else ""
        lines = [f"{self.severity}{where}: {self.message}"]
        if self.fix:
            lines.append(f"  fix: {self.fix}")
        return "\n".join(lines)


class GenerationError(Exception):
    """Raised when error diagnostics stop the generation.

    Args:
        diagnostics: The error diagnostics that stopped it.
    """

    def __init__(self, diagnostics: Sequence[Diagnostic]) -> None:
        """Keep the blocking diagnostics for API callers and format them for the CLI."""
        self.diagnostics: List[Diagnostic] = list(diagnostics)
        super().__init__("\n".join(item.render() for item in self.diagnostics))


def blocking(diagnostics: Sequence[Diagnostic]) -> List[Diagnostic]:
    """Return the diagnostics that stop the generation.

    Args:
        diagnostics: Every diagnostic the generator collected.

    Returns:
        Those of severity ``"error"``.
    """
    return [item for item in diagnostics if item.severity == "error"]


def raise_for_errors(diagnostics: Sequence[Diagnostic]) -> None:
    """Raise :class:`GenerationError` when any diagnostic is an error.

    Args:
        diagnostics: Every diagnostic the generator collected.

    Raises:
        GenerationError: If any of them is of severity ``"error"``.
    """
    errors = blocking(diagnostics)
    if errors:
        raise GenerationError(errors)
