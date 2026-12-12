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
"""Build the tiny checkpoint and corpus used by the recipe's zero-config run."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

WORDS = ["<pad>", "<bos>", "<eos>", "<unk>"]
TOKENS_PER_ROW = 2500
VOCAB_SIZE = 128


def _build_corpus(out_dir: Path, rows: int) -> list[str]:
    texts = []
    for row in range(rows):
        texts.append(" ".join(f"w{(row * 7 + step) % 60}" for step in range(TOKENS_PER_ROW)))
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    return texts


def _build_tokenizer(model_dir: Path, texts: list[str]) -> int:
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        texts,
        trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=1,
            show_progress=False,
            special_tokens=WORDS,
        ),
    )
    tokenizer.save(str(model_dir / "tokenizer.json"))
    tokenizer.model.save(str(model_dir))
    merges_path = model_dir / "merges.txt"
    merges = merges_path.read_text(encoding="utf-8").splitlines()
    if not merges or not merges[0].startswith("#version"):
        merges_path.write_text("#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8")
    specials = {"pad_token": "<pad>", "bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>"}
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "Qwen3_5Tokenizer",
                "vocab_file": "vocab.json",
                "merges_file": "merges.txt",
                "model_max_length": 16384,
                **specials,
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "special_tokens_map.json").write_text(json.dumps(specials), encoding="utf-8")
    return len(tokenizer.get_vocab())


def _build_model(model_dir: Path, vocab_size: int) -> None:
    config = Qwen3_5MoeTextConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
        architectures=["Qwen3_5MoeForCausalLM"],
    )
    config._experts_implementation = "eager"
    torch.manual_seed(0)
    Qwen3_5MoeForCausalLM(config).save_pretrained(model_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, help="directory receiving model/ and train.jsonl")
    parser.add_argument("--rows", type=int, default=64, help="number of corpus rows")
    parser.add_argument("--force", action="store_true", help="rebuild even when assets exist")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not args.force and (out_dir / "model" / "config.json").is_file() and (out_dir / "train.jsonl").is_file():
        print(f"tiny assets already present: {out_dir}")
        return
    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    texts = _build_corpus(out_dir, args.rows)
    vocab_size = _build_tokenizer(model_dir, texts)
    _build_model(model_dir, vocab_size)
    print(f"tiny assets ready: {out_dir} ({args.rows} rows, vocab {vocab_size})")


if __name__ == "__main__":
    main()
