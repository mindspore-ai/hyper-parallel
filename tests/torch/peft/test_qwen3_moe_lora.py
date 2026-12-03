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
"""Two-rank LoRA numerical and checkpoint acceptance launchers."""

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_fp32():
    """Compare FP32 FSDP training and same-topology checkpoint continuation."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_fp32", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_bf16():
    """Compare BF16 compute with FP32 main parameters and reduction."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_bf16", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_facade_bf16():
    """Check construction-time FSDP through the existing distributed setup facade."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_facade_bf16", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_ep2_fp32():
    """Compare EP2 LoRA gradients and twenty updates with a standalone reference."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_ep2_fp32", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_ep2_bf16_fsdp2():
    """Check EP2 with two-way expert data sharding on four ranks."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_ep2_bf16", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_ep4_bf16():
    """Check EP4 with expert data sharding size one on four ranks."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_ep4_bf16", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen3_moe_lora_ep2_bf16_recompute():
    """Check explicit full recomputation, EP replay and checkpoint continuation."""
    torchrun_case("tests/torch/peft/_test_qwen3_moe_lora.py", "test_ep2_bf16_recompute", num_proc=2)
