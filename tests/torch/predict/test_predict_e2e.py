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
"""Lightweight launchers for real-model prediction acceptance."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).resolve().parent / "_test_predict_e2e.py")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_greedy_matches_huggingface() -> None:
    """Feature: shared generation parity.
    Description: Compare native Qwen3 and Qwen3-MoE with HF using cache and left padding.
    Expectation: Completion tokens match exactly.
    """
    torchrun_case(_WORKER, "test_greedy_matches_huggingface", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_prediction_uses_hf_generation_config() -> None:
    """Feature: HF generation configuration inheritance.
    Description: Compare padded batches and per-call length overrides with native HF generation.
    Expectation: Qwen3 and Qwen3-MoE completions match, and shared configuration stays unchanged.
    """
    torchrun_case(_WORKER, "test_prediction_uses_hf_generation_config", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_dp_prediction_returns_local_results() -> None:
    """Feature: independent DP prediction.
    Description: Pass rank-local requests, including an empty lane and a local model exception.
    Expectation: Return ordered local results without implicit communication or file output.
    """
    torchrun_case(_WORKER, "test_dp_prediction_returns_local_results", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_cli_loads_hf_model_without_trainer() -> None:
    """Feature: standalone prediction example.
    Description: Load local HF weights, tokenizer, and generation defaults through the CLI.
    Expectation: Results match HF without Trainer, process-group initialization, or result files.
    """
    torchrun_case(_WORKER, "test_cli_loads_hf_model_without_trainer", num_proc=1)


_PARALLEL_WORKER = str(Path(__file__).resolve().parent / "_test_parallel_predict.py")


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_cp_tp_prediction() -> None:
    """Feature: context and tensor parallel prediction.
    Description: Generate with two context slices and two vocabulary shards.
    Expectation: Last logits and tokens match the training model, only the leader samples.
    """
    torchrun_case(_PARALLEL_WORKER, "test_cp_tp_prediction", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_dp_tp_prediction() -> None:
    """Feature: independent model replicas.
    Description: Feed different prompts to two TP groups with replicated logits.
    Expectation: Each pair agrees on tokens and rejects inconsistent inputs within its own group.
    """
    torchrun_case(_PARALLEL_WORKER, "test_dp_tp_prediction", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_v41_cp_ep_prediction() -> None:
    """Feature: DeepSeek V4.1 context and expert parallel prediction.
    Description: Restore a full-depth narrow model from DCP and run packed, odd-length requests.
    Expectation: Scores and completions agree with the unsharded training model.
    """
    torchrun_case(_PARALLEL_WORKER, "test_v41_cp_ep_prediction", num_proc=2)
