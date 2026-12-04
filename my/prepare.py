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

"""Prepare the accepted recipe and a deterministic text workload."""
import argparse
import json
from pathlib import Path
import yaml


def main() -> None:
    """Write one self-contained benchmark configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data = Path(args.data).resolve() if args.data else output / 'data.jsonl'
    if not args.data:
        text = (repo / 'my/benchmark-text.txt').read_text()
        with data.open('w') as stream:
            for _ in range(128):
                stream.write(json.dumps({'text': text}) + '\n')
    config = yaml.safe_load((repo / '.agent/examples/hf_text_bringup/smollm2_native.yaml').read_text())
    config['model']['config_path'] = str(Path(args.model).resolve())
    config['dataset']['model_assets']['tokenizer']['pretrained_model_name_or_path'] = config['model']['config_path']
    config['dataset']['data_path'] = str(data)
    config['training'].update(train_iters=30, lr_scheduler_iters=30)
    config['checkpoint'].update(save_ckpt=False, restore_from=None, checkpoint_dir=str(output / 'checkpoints'))
    config['model_integration']['mode'] = 'build'
    (output / 'recipe.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'Output: {output}', flush=True)


if __name__ == '__main__':
    main()
