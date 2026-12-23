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
"""Exercise deterministic buffered shuffle recovery on local records."""

import json
import tempfile
import unittest
from pathlib import Path

from hyper_parallel.data.online.iterable import build_online_iterable_source
from hyper_parallel.data.parallel import DataLoaderParallelContext


class TestShuffleReplay(unittest.TestCase):
    """Check exact record order, including the last partial buffer."""

    def test_restart(self) -> None:
        """Reconstruct the same suffix at startup, mid-stream and during draining."""
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for shard in range(4):
                path = Path(directory) / f"part-{shard}.jsonl"
                path.write_text("".join(json.dumps({"id": shard * 32 + i}) + "\n" for i in range(32)))
                files.append(str(path))

            def build(rank: int, replay: bool = True, size: int = 8):
                return build_online_iterable_source(
                    data_path=files, dataloader_context=DataLoaderParallelContext(dp_rank=rank, dp_world_size=2),
                    data_config=dict(shuffle=True, shuffle_replay=replay, shuffle_buffer_size=size, random_seed=42),
                )

            combined = []
            for rank in range(2):
                native = build(rank, False)
                native.set_epoch(1)
                expected = list(native)
                combined.extend(item["id"] for item in expected)
                for cut in (0, 16, 61, 64):
                    original = build(rank)
                    original.set_epoch(1)
                    iterator = iter(original)
                    prefix = [next(iterator) for _ in range(cut)]
                    saved = original.state_dict()
                    restored = build(rank)
                    restored.load_state_dict(saved)
                    self.assertEqual(prefix + list(restored), expected)
                    with self.assertRaisesRegex(ValueError, "Incompatible"):
                        build(rank, size=4).load_state_dict(saved)
            self.assertEqual(sorted(combined), list(range(128)))

    def test_snapshot(self) -> None:
        """Resume a frozen buffer after further reads, including a partial tail."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(40)), encoding="utf-8")

            def build():
                return build_online_iterable_source(
                    data_path=str(path), data_config=dict(shuffle=True, shuffle_snapshot=True,
                                                         shuffle_buffer_size=8, random_seed=42))

            for cut in (0, 1, 22, 32, 38, 40):
                source = build()
                source.set_epoch(2)
                iterator = iter(source)
                prefix = [next(iterator) for _ in range(cut)]
                saved = source.state_dict()
                expected = list(iterator)
                restored = build()
                restored.load_state_dict(saved)
                self.assertEqual(list(restored), expected)
                self.assertEqual(sorted(item["id"] for item in prefix + expected), list(range(40)))
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    build().load_state_dict({**saved, "seed": 11})

    def test_local_blend(self) -> None:
        """Restore independent prefixes as well as the weighted selector."""
        with tempfile.TemporaryDirectory() as directory:
            sources = []
            for shard, weight in enumerate((0.7, 0.3)):
                path = Path(directory) / f"part-{shard}.jsonl"
                path.write_text("".join(json.dumps({"id": shard * 40 + i}) + "\n" for i in range(40)),
                                encoding="utf-8")
                sources.append(dict(data_path=str(path), weight=weight))
            for mode in ("shuffle_replay", "shuffle_snapshot"):
                config = {mode: True, "shuffle": True, "sources": sources, "shuffle_buffer_size": 8,
                          "stopping_strategy": "all_exhausted"}
                source = build_online_iterable_source(data_config=config)
                iterator = iter(source)
                for _ in range(20):
                    next(iterator)
                saved = source.state_dict()
                restored = build_online_iterable_source(data_config=config)
                restored.load_state_dict(saved)
                self.assertEqual(list(iterator), list(restored))
                changed = build_online_iterable_source(data_config={**config, "sources": sources[::-1]})
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    changed.load_state_dict(saved)
