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
"""Evaluate an existing CPU model and DataLoader without YAML or a Trainer.

Run from the repository root after an editable install:
    python examples/evaluation/evaluate_objects.py
"""

import json
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from hyper_parallel.components.losses import ModelOutputLoss
from hyper_parallel.evaluation import evaluate


class TinyCausalLM(torch.nn.Module):
    """Predict each next token from the current token for a small CPU example."""

    def __init__(self) -> None:
        """Create an eight-token model without downloaded weights."""
        super().__init__()
        self.projection = torch.nn.Embedding(8, 8)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        """Return causal next-token loss using unshifted labels.

        Args:
            input_ids: Integer token IDs, shaped [batch, sequence].
            labels: Matching unshifted targets; -100 excludes padding.
            use_cache: Accepted for the causal-LM interface; this model has no cache.

        Returns:
            A model output with token-mean loss and logits.
        """
        del use_cache
        logits = self.projection(input_ids)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1), ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


def main() -> None:
    """Reuse model/data objects and return Loss/PPL plus exact sample counts."""
    torch.manual_seed(42)
    model = TinyCausalLM()
    tokens = torch.tensor([[1, 2, 3, 4, 0, 0], [2, 3, 4, 5, 6, 0], [3, 4, 5, 0, 0, 0]])
    labels = tokens.masked_fill(tokens.eq(0), -100)
    samples = [{"input_ids": ids, "labels": target} for ids, target in zip(tokens, labels)]
    dataloader = DataLoader(samples, batch_size=2, shuffle=False)
    report = evaluate(model=model, dataloader=dataloader, loss_fn=ModelOutputLoss(), max_batches=20)
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
