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
"""Torch-free tests for the dry-run runtime patch mechanics."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.tools.dryrun import runtime_patches


class TestDryRunPatchHelpers(unittest.TestCase):
    """Pure helper checks that do not import torch."""

    def test_all_to_all_rejects_bad_counts_and_returns_payload(self):
        rows = SimpleNamespace(shape=(6, 4))
        self.assertIs(
            runtime_patches._dry_run_all_to_all(rows, [4, 2], [4, 2]),  # pylint: disable=protected-access
            rows,
        )
        with self.assertRaisesRegex(ValueError, "send counts sum"):
            runtime_patches._dry_run_all_to_all(rows, [4, 1], [5])  # pylint: disable=protected-access
        with self.assertRaisesRegex(ValueError, "receive counts"):
            runtime_patches._dry_run_all_to_all(rows, [3, 3], [4, 1])  # pylint: disable=protected-access

    def test_count_exchange_returns_a_copy(self):
        counts = SimpleNamespace(clone=lambda: "cloned")
        self.assertEqual(
            runtime_patches._dry_run_ep_exchange_counts(counts, object()),  # pylint: disable=protected-access
            "cloned",
        )

    def test_scalar_patches_force_single_process_duties(self):
        """The simulated rank owns the index cache and gathers only its own object."""
        self.assertTrue(
            runtime_patches._dry_run_is_index_cache_owner(3))  # pylint: disable=protected-access
        marker = object()
        self.assertEqual(
            runtime_patches._dry_run_all_gather_object(marker, 8, True),  # pylint: disable=protected-access
            [marker],
        )


class _PatchModule(types.ModuleType):
    """Declare the dynamic attributes used to check alias replacement and restoration."""

    __name__: str
    target: object
    alias: object


class TestPatcher(unittest.TestCase):
    """Replacements reach imported aliases and are restored in reverse."""

    def test_aliases_are_replaced_and_restored(self):
        """Every imported alias is replaced inside the scope and restored on exit."""
        def original():
            return "original"

        def replacement():
            return "replacement"

        module_a = _PatchModule("hyper_parallel._patcher_test_a")
        module_a.target = original
        module_b = _PatchModule("hyper_parallel._patcher_test_b")
        module_b.alias = original
        modules = {
            module_a.__name__: module_a,
            module_b.__name__: module_b,
        }
        with patch.dict(sys.modules, modules):
            patcher = runtime_patches._Patcher()
            patcher.patch(module_a, "target", replacement, aliases=True)
            self.assertIs(module_a.target, replacement)
            self.assertIs(module_b.alias, replacement)
            patcher.restore()
        self.assertIs(module_a.target, original)
        self.assertIs(module_b.alias, original)

    def test_late_imported_alias_is_restored(self):
        """A module imported inside the scope gets its alias restored on exit."""
        # A module imported inside the with block binds the patched function
        # after patch() scanned sys.modules; restore() must still revert it.
        def original():
            return "original"

        def replacement():
            return "replacement"

        module_a = _PatchModule("hyper_parallel._patcher_late_a")
        module_a.target = original
        module_b = _PatchModule("hyper_parallel._patcher_late_b")
        late = _PatchModule("hyper_parallel._patcher_late_c")
        modules = {
            module_a.__name__: module_a,
            module_b.__name__: module_b,
        }
        with patch.dict(sys.modules, modules):
            patcher = runtime_patches._Patcher()
            patcher.patch(module_a, "target", replacement, aliases=True)
            late.alias = module_a.target
            sys.modules[late.__name__] = late
            self.assertIs(late.alias, replacement)
            patcher.restore()
        self.assertIs(module_a.target, original)
        self.assertIs(late.alias, original)


if __name__ == "__main__":
    unittest.main()
