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

"""Measure 30 complete optimizer updates and summarize causal MFU on updates 9-30."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
import torch
import torch.distributed as dist
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer


class BenchmarkTrainer(TextTrainer):
    """Record synchronized updates without parameter or gradient dumps."""

    def __init__(self, config, output: Path) -> None:
        super().__init__(config)
        if dist.get_world_size() != 1:
            raise ValueError('This retained best recipe is a single-card benchmark')
        if (config.training.global_batch_size, config.training.micro_batch_size,
                config.to_dict()['dataset']['data_transform']['max_seq_len']) != (36, 9, 4096):
            raise ValueError('Expected GBS36/MBS9/SEQ4096')
        self.output = output
        self.rows = []
        self.shapes = []
        self.base.model.register_forward_pre_hook(self._record_shape, with_kwargs=True)

    def _record_shape(self, module, args, kwargs) -> None:
        del module
        values = kwargs.get('input_ids')
        if values is None and args:
            values = args[0]
        if values is None:
            raise ValueError('Cannot observe actual input_ids')
        self.shapes.append(tuple(values.shape))

    def train_step(self, iterator):
        """Time a complete update with device synchronization at both boundaries.

        Args:
            iterator: The unchanged framework training iterator.
        """
        self.shapes = []
        dist.barrier()
        torch.npu.synchronize()
        started = time.perf_counter()
        metrics = super().train_step(iterator)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - started
        if self.shapes != [(9, 4096)] * 4:
            raise ValueError(f'Unexpected actual microbatches: {self.shapes}')
        cfg = self.base.model.config
        tokens = sum(batch * seq for batch, seq in self.shapes)
        pairs = sum(batch * seq * (seq + 1) // 2 for batch, seq in self.shapes)
        hidden = cfg.hidden_size
        query = cfg.num_attention_heads * (getattr(cfg, 'head_dim', None) or hidden // cfg.num_attention_heads)
        kv = cfg.num_key_value_heads * (getattr(cfg, 'head_dim', None) or hidden // cfg.num_attention_heads)
        flops = (6 * cfg.num_hidden_layers * tokens * (hidden * (query + 2 * kv) + query * hidden)
                 + 18 * cfg.num_hidden_layers * tokens * hidden * cfg.intermediate_size
                 + 6 * tokens * hidden * cfg.vocab_size + 12 * cfg.num_hidden_layers * query * pairs)
        row = {'step': self.base.state.global_step, 'time_s': elapsed,
               'loss': float(metrics['loss']), 'grad_norm': float(metrics['grad_norm']),
               'model_flops': flops, 'microbatches': self.shapes}
        if not all(math.isfinite(row[key]) for key in ('time_s', 'loss', 'grad_norm')):
            raise ValueError('Nonfinite benchmark metrics')
        self.rows.append(row)
        with (self.output / 'steps.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        return metrics


def main() -> None:
    """Run the fixed workload and write an audited performance result."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    trainer = BenchmarkTrainer(parse_training_args([args.recipe]), output)
    trainer.train()
    if [row['step'] for row in trainer.rows] != list(range(1, 31)):
        raise ValueError('Expected exactly 30 optimizer updates')
    window = trainer.rows[8:30]
    seconds = math.fsum(row['time_s'] for row in window)
    result = {'status': 'completed', 'mfu_percent': math.fsum(row['model_flops'] for row in window) / seconds / 270e12 * 100,
              'mean_step_seconds': seconds / 22, 'median_step_seconds': statistics.median(row['time_s'] for row in window),
              'window': [9, 30], 'actual_optimizer_updates': 30, 'world_size': 1,
              'gbs': 36, 'mbs': 9, 'seq': 4096, 'peak_tflops_per_die': 270,
              'checkpoint_layers': 2, 'tensor_dumps': False,
              'scope': 'Performance only; not a new numerical-equivalence validation'}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"MFU={result['mfu_percent']:.4f}% mean_step={result['mean_step_seconds']:.6f}s window=9-30 peak=270TFLOPS/card", flush=True)


if __name__ == '__main__':
    main()
