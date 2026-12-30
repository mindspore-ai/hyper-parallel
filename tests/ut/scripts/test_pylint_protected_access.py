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
"""Exercise the repository's two lint entry points against the same paths."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


_ROOT = Path(__file__).resolve().parents[3]
_FILTER = ".jenkins/check/config/filter_pylint.txt"
_HOOK = "scripts/pre-commit/run_pylint.py"
_AUTOGIT = _ROOT / ".agent/skills/autogit/scripts/lint_check.py"
_HEADER = "\n".join(Path(__file__).read_text(encoding="utf-8").splitlines()[:14]) + "\n"
_ACCESS = "def _read(obj):\n    return obj._internal\n"
_RUN_CHECK = (
    "import runpy, sys\n"
    "check = runpy.run_path(sys.argv[1])[sys.argv[2]]\n"
    "passed, report = check(sys.argv[3:])\n"
    "print(report)\n"
    "sys.exit(not passed)\n"
)


@unittest.skipUnless(shutil.which("pylint") and _AUTOGIT.is_file(), "requires Pylint and a source checkout")
class TestProtectedAccess(unittest.TestCase):
    """Run the actual checkers in a temporary checkout without touching staged files."""

    def setUp(self) -> None:
        """Stage the repository settings and lint hook in an isolated directory."""
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        for name in (".pylintrc", _FILTER, _HOOK, "scripts/pylint_hyperparallel.py"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_ROOT / name, target)

    def _write_files(self, files: dict[str, str]) -> None:
        for name, source in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_HEADER + source, encoding="utf-8")

    def _run(self, *args: str) -> tuple[int, str]:
        result = subprocess.run(
            [sys.executable, *args], cwd=self.root, text=True,
            capture_output=True, check=False, timeout=60,
        )
        return result.returncode, (result.stdout + result.stderr).replace("\\", "/")

    def _check(self, files: dict[str, str], expected: set[str], other_error: str = "") -> None:
        self._write_files(files)
        for args in ([_HOOK], ["-c", _RUN_CHECK, str(_AUTOGIT), "run_pylint_review"]):
            with self.subTest(entry=args[0]):
                status, output = self._run(*args, *files)
                actual = {line.split(":", 1)[0] for line in output.splitlines() if "W0212" in line}
                self.assertEqual(actual, expected, output)
                if other_error:
                    self.assertIn(other_error, output)
                self.assertEqual(status != 0, bool(expected or other_error), output)

    def test_mixed_batch(self) -> None:
        """Feature: Path-specific protected access.
        Description: Lint exempt files, similar paths and regular files in the same batch.
        Expectation: Only the named directory and exact file are exempt.
        """
        self._check({
            "tests/ut/subdir/allowed.py": _ACCESS,
            "tests/common/helper.py": _ACCESS,
            "scripts/train_lm.py": _ACCESS,
            "tests/ut_other/sibling.py": _ACCESS,
            "nested/scripts/train_lm.py": _ACCESS,
            "hyper_parallel/models/model.py": _ACCESS,
        }, {"tests/common/helper.py", "tests/ut_other/sibling.py",
            "nested/scripts/train_lm.py", "hyper_parallel/models/model.py"})

    def test_exempt_only(self) -> None:
        """Feature: Exit status for exempt access.
        Description: Check an exempt directory and a single exempt file.
        Expectation: Both lint entry points pass without diagnostics.
        """
        self._check({"tests/ut/allowed.py": _ACCESS, "scripts/train_lm.py": _ACCESS}, set())

    def test_unrelated_error(self) -> None:
        """Feature: Other checks in exempt files.
        Description: Include an undefined name in the same file as an exempt access.
        Expectation: Both lint entry points report the undefined name and fail.
        """
        self._check({"tests/ut/other.py": _ACCESS + "\n\nVALUE = undefined_name\n"}, set(), "E0602")

    def test_missing_filter(self) -> None:
        """Feature: Checkouts without Jenkins configuration.
        Description: Run with the path list removed.
        Expectation: Protected access stays enabled.
        """
        (self.root / _FILTER).unlink()
        self._check({"tests/ut/checked.py": _ACCESS}, {"tests/ut/checked.py"})

    def test_tool_failure(self) -> None:
        """Feature: Linter configuration errors.
        Description: Configure an invalid worker count before analyzing any file.
        Expectation: Both entry points fail even without a file diagnostic.
        """
        (self.root / ".pylintrc").write_text("[MASTER]\njobs=bad-count\n", encoding="utf-8")
        self._check({"tests/ut/checked.py": _ACCESS}, set(), "bad-count")

    def test_system_test_marks(self) -> None:
        """Feature: AutoGit's test marker check.
        Description: Check a unit test and a system test without markers together.
        Expectation: Only the system test requires an arg_mark decorator.
        """
        unit, system = "tests/ut/test_local.py", "tests/torch/test_launcher.py"
        self._write_files(dict.fromkeys((unit, system), "def test_example():\n    pass\n"))
        status, output = self._run("-c", _RUN_CHECK, str(_AUTOGIT), "run_arg_mark_check", unit, system)
        self.assertEqual(status, 1, output)
        self.assertIn(system, output)
        self.assertNotIn(unit, output)
