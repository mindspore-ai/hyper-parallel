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
"""Unit tests for custom_ops module loading logic."""
import importlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

os.environ["HYPER_PARALLEL_PLATFORM"] = "mindspore"

_MODULE_NAME = "hyper_parallel_custom_ops_ms"
_PKG = "hyper_parallel.platform.mindspore.custom_ops.custom_op_impl"


def _force_reimport():
    """Remove cached module to allow clean re-import in each test."""
    for key in list(sys.modules):
        if key == _PKG or key.startswith(_PKG + "."):
            del sys.modules[key]
    sys.modules.pop(_MODULE_NAME, None)


class TestCustomOpsLoading(unittest.TestCase):
    """Tests for custom_ops module loading logic."""

    def setUp(self):
        _force_reimport()
        self._mock_ms = MagicMock()
        self._patcher = patch.dict(sys.modules, {"mindspore": self._mock_ms})
        self._patcher.start()
        super().setUp()

    def tearDown(self):
        self._patcher.stop()
        _force_reimport()
        super().tearDown()

    def test_imports_prebuilt_so_when_available(self):
        """Pre-built .so module is imported when it exists in sys.modules."""
        mock_mod = MagicMock()
        with patch.dict(sys.modules, {_MODULE_NAME: mock_mod}):
            from hyper_parallel.platform.mindspore.custom_ops import custom_op_impl

        self.assertIs(custom_op_impl._custom_ops, mock_mod)

    def test_build_lib_added_to_sys_path(self):
        """build/lib is added to sys.path before attempting import."""
        from hyper_parallel.platform.mindspore.custom_ops import custom_op_impl

        expected_suffix = os.path.join("custom_ops", "build", "lib")
        build_lib_paths = [p for p in sys.path if expected_suffix in p]
        self.assertTrue(build_lib_paths, f"build/lib not found in sys.path: {sys.path[:5]}")

    def _load_prebuilt(self, **symbols):
        """Load a real wrapper module with a pre-IndexPool extension."""
        extension = SimpleNamespace(npu_situ_glu=MagicMock(), npu_lightning_indexer_enhance=MagicMock(), **symbols)
        with patch.dict(sys.modules, {_MODULE_NAME: extension}):
            impl = importlib.import_module(_PKG)
        self._mock_ms.ops.CustomOpBuilder.assert_not_called()
        return impl

    @patch.dict(os.environ, {"HP_CUSTOM_OPS_NO_AUTO_REBUILD": "0"})
    def test_indexpool_checks_only_requested_binding(self) -> None:
        """Existing dense calls work until the first sparse call needs a newer extension."""
        dense = MagicMock()
        impl = self._load_prebuilt(npu_index_pool_dense_kl_teacher_block=dense)
        query = MagicMock(shape=(3, 16, 576))
        key = MagicMock(shape=(8, 1, 576))
        updated = MagicMock()
        with patch.object(impl, "_build_custom_ops", return_value=updated) as build:
            impl.npu_index_pool_dense_kl_teacher_block(
                None, None, None, None, SimpleNamespace(shape=(8, 16, 192)), None, None, 4, 0.125, 512)
            dense.assert_called_once()
            build.assert_not_called()
            for _ in range(2):
                impl.npu_index_pool_sparse_teacher(query, key, key, key, key, None, None, 0.125, 8)
            build.assert_called_once()
            self.assertEqual(updated.npu_index_pool_sparse_teacher.call_count, 2)

    @patch.dict(os.environ, {"HP_CUSTOM_OPS_NO_AUTO_REBUILD": "1"})
    def test_indexpool_disabled_rebuild_rejects_cached_selector(self) -> None:
        """The unsafe cached selector must never be used as a fallback."""
        cached = MagicMock()
        impl = self._load_prebuilt(npu_pool_key_indexer=cached)
        query = MagicMock(ndim=4, shape=(1, 16, 8, 128))
        with self.assertRaisesRegex(RuntimeError, "npu_pool_key_indexer_uncached.*NO_AUTO_REBUILD"):
            impl.npu_pool_key_indexer(query, query, MagicMock(shape=query.shape[:3]), 0, 2048, 4)
        cached.assert_not_called()
        self._mock_ms.ops.CustomOpBuilder.assert_not_called()

    @patch.dict(os.environ, {"HP_CUSTOM_OPS_NO_AUTO_REBUILD": "0"})
    def test_indexpool_rechecks_symbol_after_build(self) -> None:
        """Report an incompatible rebuild without retrying in a loop."""
        impl = self._load_prebuilt()
        with patch.object(impl, "_build_custom_ops", return_value=SimpleNamespace()) as build:
            with self.assertRaisesRegex(RuntimeError, "still lacks npu_index_pool_dense_kl_teacher_block"):
                impl.npu_index_pool_dense_kl_teacher_block(
                    None, None, None, None, SimpleNamespace(shape=(8, 16, 192)), None, None, 4, 0.125, 512)
            build.assert_called_once()

    def test_dense_mla_packs_only_eligible_rows(self) -> None:
        """Respect the kernel packing threshold and keep short tails and large heads on TND."""
        packed, causal = MagicMock(), MagicMock()
        impl = self._load_prebuilt(npu_index_pool_dense_mla_bsnd=packed, npu_index_pool_dense_mla_teacher=causal)
        key, lse = MagicMock(shape=(1027, 1, 576)), MagicMock()
        for rows, heads, use_pack in [(16, 32, True), (256, 32, True), (8, 64, True),
                                      (15, 32, False), (256, 48, False), (256, 128, False)]:
            with self.subTest(rows=rows, heads=heads):
                packed.reset_mock()
                causal.reset_mock()
                query = MagicMock(shape=(rows, heads, 576))
                result = impl._dense_mla_probs(query, key, lse, 0.125)
                if use_pack:
                    packed.assert_called_once_with(query[None], key[None], lse[None], 0.125)
                    self.assertIs(result, packed.return_value[0])
                    causal.assert_not_called()
                else:
                    causal.assert_called_once()
                    self.assertIs(result, causal.return_value)
                    packed.assert_not_called()

    def test_dense_mla_uses_raw_length_with_tail(self) -> None:
        """The Student sees the full causal offset even when the last pool is incomplete."""
        student = MagicMock()
        impl = self._load_prebuilt(npu_index_pool_kl_from_teacher=student)
        query = SimpleNamespace(shape=(7, 16, 576))
        key = SimpleNamespace(shape=(11, 1, 576))
        bank = SimpleNamespace(shape=(2, 1, 128))
        with patch.object(impl, "_dense_mla_target") as target:
            impl.npu_index_pool_dense_kl_teacher_block(None, bank, None, query, key, None, None, 4, 0.125, 2048)
            target.assert_called_once_with(query, key, None, None, 4, 0.125)
            student.assert_called_once_with(None, bank, None, target.return_value, 11, 4, 2048)
            with self.assertRaisesRegex(ValueError, "one Student key"):
                impl.npu_index_pool_dense_kl_teacher_block(None, key, None, query, key, None, None, 4, 0.125, 2048)


if __name__ == "__main__":
    unittest.main()
