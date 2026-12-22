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
"""Observe packed inputs and reproduce optional keyword insertion after step one."""
import hashlib
import os

from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer


class ObservedTextTrainer(TextTrainer):
    """Capture batch identity and replay the R010 structural change."""

    def train_step(self, data_iterator):
        """Record the full-precision optimizer-step loss and preclip norm."""
        result = super().train_step(data_iterator)
        if int(os.environ["RANK"]) == 0:
            step = self.base.state.global_step
            print(f"METRIC step={step} loss={result['loss']} grad_norm={result['grad_norm']}", flush=True)
        return result

    def forward_backward_step(self, data_iterator):
        """Observe the exact batch passed to the original training step."""
        original = self.base.get_batch
        step = self.base.state.global_step + 1
        rank = int(os.environ["RANK"])

        class ObservedBatchGetter:
            """Preserve the batch getter's graph-runtime adapter."""

            runtime_input_adapter = getattr(original, "runtime_input_adapter", None)

            def __call__(self, iterator):
                model_inputs, loss_inputs = original(iterator)
                packed = model_inputs["packed_seq_params"]
                bounds = packed.cu_seq_lens.detach().cpu().contiguous()
                tokens = model_inputs["input_ids"].detach().cpu().contiguous()
                digest = hashlib.sha256()
                digest.update(tokens.numpy().tobytes())
                digest.update(bounds.numpy().tobytes())
                for name in ("shift_labels", "labels", "loss_mask"):
                    if name in loss_inputs and loss_inputs[name] is not None:
                        digest.update(loss_inputs[name].detach().cpu().contiguous().numpy().tobytes())
                digest = digest.hexdigest()
                inject = os.environ.get("INJECT_SCHEMA")
                if inject == "stable" or (inject == "1" and step >= 2):
                    model_inputs = dict(model_inputs, validation_extra_kwarg=model_inputs["input_ids"][:, :1])
                if rank in (0, 2, 4, 6):
                    print(
                        f"OBS rank={rank} step={step} boundaries={len(bounds)} "
                        f"odd={[value for value in bounds.tolist() if value % 2][:8]} "
                        f"extra={'validation_extra_kwarg' in model_inputs} sha256={digest}",
                        flush=True,
                    )
                return model_inputs, loss_inputs

        self.base.get_batch = ObservedBatchGetter()
        try:
            result = super().forward_backward_step(data_iterator)
            if rank == 0 and self.base.graph_compiler is not None:
                compiled = self.base.graph_compiler._joint_graph
                print(f"GRAPH rank=0 step={step} identity={id(compiled)}", flush=True)
            return result
        finally:
            self.base.get_batch = original


if __name__ == "__main__":
    ObservedTextTrainer(parse_training_args()).train()
