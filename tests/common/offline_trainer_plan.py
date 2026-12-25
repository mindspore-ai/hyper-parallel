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
"""Offline training plans for CPU tests without model or optimizer setup."""

from types import SimpleNamespace

import torch

from hyper_parallel.trainer.base import BaseTrainer


class OfflineTrainerPlan(BaseTrainer):
    """Exercise the trainer's own epoch planning with a test loader."""

    @classmethod
    def build(cls, loader, limit: int, context=None) -> "OfflineTrainerPlan":
        """Compute the plan on the current rank, including non-source TP peers."""
        plan = cls.__new__(cls)
        plan.device = torch.device("cpu")
        plan.dataloader_context = context
        plan.train_dataloader = loader
        plan.num_micro_batches = 1
        plan.config = SimpleNamespace(
            training=SimpleNamespace(epochs=None, train_iters=limit, train_samples=None),
            dataloader=SimpleNamespace(get_batch=SimpleNamespace(callable=None, source_type="offline")),
        )
        plan._compute_train_iters()
        return plan
