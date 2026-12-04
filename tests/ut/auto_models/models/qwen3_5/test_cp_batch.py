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
"""Cover multi-row Qwen GDN P2P data preparation on CPU."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch
import yaml

from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.models.qwen3_5.cp_batch import GDNCPDataCollator, GDNCPParallelBatch
from tests.common.mark_utils import arg_mark

_RECIPE = (Path(__file__).resolve().parents[5] / "hyper_parallel" / "models" / "qwen3_6_moe" / "recipes"
           / "train_online_p2p_kv_allgather.yaml")


class TestGDNCPBatch(TestCase):
    """Exercise the recipe's collator and the two decoder CP slices."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unpacked_micro_batches(self):
        """Feature: Multi-sample GDN P2P data preparation.
        Description: Collate rows of different lengths and prepare both CP slices.
        Expectation: Each row stays independent and right padding remains unsupervised.
        """
        options = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))["dataloader"]["get_batch"]
        self.assertEqual(options.pop("_target_"), f"{GDNCPParallelBatch.__module__}.GDNCPParallelBatch")
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        collate = GDNCPDataCollator(mesh_context=mesh)
        samples = [{"input_ids": torch.arange(length), "labels": torch.arange(1, length + 1)}
                   for length in (65, 19)]
        for count in (1, 2):
            with self.subTest(count=count):
                batch = collate(samples[:count])
                self.assertEqual(batch["input_ids"].shape, (count, 128))
                self.assertEqual(batch["cu_seq_lens"].tolist(), list(range(0, (count + 1) * 128, 128)))
                for rank in (0, 1):
                    context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
                    runtime = GDNCPParallelBatch(
                        mesh_context=mesh, device="cpu", tokenizer=None,
                        data_config={"create_attention_mask_in_dataloader": False}, pp_shared_data=False,
                        dataloader_context=context, **options,
                    )
                    model, loss = runtime(iter((batch,)))
                    start = rank * 64
                    expected_positions = torch.arange(start, start + 64).expand(count, -1)
                    torch.testing.assert_close(model["position_ids"], expected_positions)
                    self.assertEqual(model["attention_mask"], {"full_attention": None, "linear_attention": None})
                    self.assertNotIn("cu_seq_lens", model)
                    torch.testing.assert_close(model["shift_labels"], batch["labels"][:, start:start + 64])
                    expected_count = sum(max(0, min(64, item["labels"].numel() - start)) for item in samples[:count])
                    self.assertEqual(loss["loss_mask"].sum().item(), expected_count)
                self.assertEqual(batch["labels"][0, 65:].unique().tolist(), [IGNORE_INDEX])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_reject_packed_conversations(self):
        """Feature: GDN P2P recurrent state isolation.
        Description: Submit two packed conversations in one physical row.
        Expectation: The collator rejects the input before model execution.
        """
        sample = {"input_ids": torch.arange(4), "labels": torch.arange(4),
                  "cu_seq_lens": torch.tensor([0, 2, 4])}
        with self.assertRaisesRegex(ValueError, "one conversation per batch row"):
            GDNCPDataCollator()([sample])
