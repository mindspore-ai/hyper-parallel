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
"""UT for the path handling of sharded safetensors checkpoint indexes."""
import json
import tempfile
import unittest
from pathlib import Path

from hyper_parallel.components.checkpoint.load_groups import _index_sharded_checkpoint


def _write_index(directory: Path, weight_map: dict) -> Path:
    """Write one safetensors index file whose weight_map is the given mapping."""
    index_path = directory / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    return index_path


class TestIndexShardedCheckpoint(unittest.TestCase):
    """Shard paths from the index must stay inside the checkpoint directory."""

    def test_valid_shard_is_indexed(self):
        """A shard inside the checkpoint directory resolves to that file."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "model-00001-of-00002.safetensors"
            shard.write_bytes(b"")
            index_path = _write_index(root, {"weight": shard.name})
            index = _index_sharded_checkpoint(root, index_path)
        self.assertEqual(index.files_by_key, {"weight": shard})

    def test_parent_traversal_rejected(self):
        """A shard path walking out of the checkpoint directory is refused."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = _write_index(root, {"weight": "../../outside.safetensors"})
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_absolute_path_rejected(self):
        """An absolute shard path is refused instead of replacing the directory."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = _write_index(root, {"weight": "/opt/other/model.safetensors"})
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_non_safetensors_shard_rejected(self):
        """A shard path outside the safetensors naming is refused."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "payload.bin").write_bytes(b"")
            index_path = _write_index(root, {"weight": "payload.bin"})
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_unreadable_index_rejected(self):
        """A corrupt index file is refused with the parse error attached."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "model.safetensors.index.json"
            index_path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_absent_index_rejected(self):
        """A missing index file is refused instead of crashing on the read."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, root / "absent.safetensors.index.json")

    def test_missing_weight_map_rejected(self):
        """An index without a weight_map entry is refused."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "model.safetensors.index.json"
            index_path.write_text(json.dumps({"metadata": {"total_size": 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_empty_weight_map_rejected(self):
        """An index whose weight_map carries no tensors is refused."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = _write_index(root, {})
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)

    def test_missing_shard_file_rejected(self):
        """A listed shard absent from the checkpoint directory is refused."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = _write_index(root, {"weight": "model-00001-of-00002.safetensors"})
            with self.assertRaises(ValueError):
                _index_sharded_checkpoint(root, index_path)
