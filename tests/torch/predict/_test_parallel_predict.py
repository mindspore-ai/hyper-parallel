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
"""Full-prefix prediction against the unsharded training forward."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
import torch.distributed as dist

from hyper_parallel.components.ops import ops
from hyper_parallel.core.distributed_checkpoint import save
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.infer import GenerationConfig
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.predict import build_predictor
from hyper_parallel.trainer.runtime.build import model_builder
from hyper_parallel.trainer.runtime.distributed import destroy_process_group
from tests.common.deepseek_v41_pipeline import make_config
from tests.torch.predict._test_predict_e2e import _device, _model

_MODELS = Path(__file__).resolve().parents[3] / "hyper_parallel/models"


class _Tokenizer:
    """Expose exact token IDs, including zero, for comparison."""

    pad_token_id = 0
    eos_token_id = None

    def encode(self, text: str, **_kwargs: object) -> list[int]:
        """Parse numeric prompts.

        Args:
            text: Space-separated token IDs.
        """
        return list(map(int, text.split()))

    def decode(self, tokens: list[int], **_kwargs: object) -> str:
        """Preserve the exact completion.

        Args:
            tokens: Generated token IDs.
        """
        return " ".join(map(str, tokens))


@torch.no_grad()
def _check_scores(reference, predictor, prompts):
    """Compare each real row end with a labeled training forward before sampling."""
    ids = torch.tensor([_Tokenizer().encode(text) for text in prompts])
    width = ids.size(1)
    boundaries = torch.arange(0, ids.numel() + 1, width, dtype=torch.int32)
    batch = {"input_ids": ids, "labels": ids.roll(-1, dims=1), "cu_seq_lens": boundaries}
    training_inputs, _ = reference.get_batch(iter([batch]))
    expected = reference.model(**training_inputs, use_cache=False).logits.reshape(*ids.shape, -1)[:, -1:]
    prefix = ids.to(predictor.device)
    inputs = predictor.get_batch.build_prediction_inputs(prefix)
    assert "labels" not in inputs
    local = predictor.model(**inputs, use_cache=False).logits
    actual = predictor.parallel.last_logits(local, prefix, GenerationConfig(use_cache=False))
    tolerance = 0.02 if expected.dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual.float(), expected.float(), atol=tolerance, rtol=tolerance)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def _check_sampling(predictor, prompts):
    """Use different RNGs on purpose. Only the local group leader may advance its RNG."""
    group = predictor.parallel.group
    rank = dist.get_rank(group)
    rng = torch.Generator(device=predictor.device).manual_seed(73 + rank)
    predictor.rng = rng
    before = rng.get_state().clone()
    records = predictor.predict(prompts, max_new_tokens=3, do_sample=True, top_k=8, top_p=0.9, eos_token_id=None)
    assert torch.equal(rng.get_state(), before) == (rank != 0)
    copies = [None] * dist.get_world_size(group)
    dist.all_gather_object(copies, records, group=group)
    assert all(item == records for item in copies)
    assert predictor.predict([]) == []
    with pytest.raises(ValueError):
        predictor.predict(prompts if rank else [])
    with pytest.raises(ValueError):
        predictor.predict(prompts, max_new_tokens=rank + 1)
    with pytest.raises(ValueError):
        predictor.predict(prompts, use_cache=bool(rank))


def _qwen_case(cp_size: int) -> None:
    device, backend = _device()
    with TemporaryDirectory() as directory:
        _model("cpu").save_pretrained(directory)
        cfg = load_training_config(_MODELS / "qwen3/recipe/qwen3.yaml")
        cfg.model = cfg.model.replace(pretrained_model_name_or_path=directory, torch_dtype="float32")
        with pytest.raises(ValueError, match="initialized process group"):
            build_predictor(cfg, parallel=True, tokenizer=_Tokenizer())
        reference = build_predictor(cfg, tokenizer=_Tokenizer(), batch_size=2)
        cfg.accelerator.cp_size = cp_size
        cfg.accelerator.tp_size = 2
        cfg.accelerator.loss_parallel = cp_size > 1
        cfg.model = cfg.model.replace(config_overrides={"kv_cp_size": cp_size})
        dist.init_process_group(backend)
        try:
            predictor = build_predictor(cfg, parallel=True, tokenizer=_Tokenizer(), batch_size=2)
            assert predictor.model.lm_head.weight.shape[0] == 16
            replica = predictor.parallel.mesh.dp_rank
            prompts = [f"{3 + replica} 4 5", "6 7 8"]
            _check_scores(reference, predictor, prompts)
            # Equal lengths, then a one-token row whose last token belongs to CP rank zero.
            requests = [*prompts, "9"]
            settings = {"max_new_tokens": 4, "do_sample": False, "eos_token_id": None}
            expected = reference.predict(requests, **settings)
            assert predictor.predict(requests, **settings) == expected
            eos = int(expected[0]["generated_text"].split()[0])
            settings["eos_token_id"] = eos
            assert predictor.predict(requests, **settings) == reference.predict(requests, **settings)
            _check_sampling(predictor, prompts)
            predictor.max_batch_tokens = 3
            with pytest.raises(ValueError, match="max_batch_tokens"):
                predictor.predict(prompts, max_new_tokens=1)
        finally:
            destroy_process_group()


def test_cp_tp_prediction() -> None:
    """Combine two CP ranks and two vocabulary shards."""
    _qwen_case(cp_size=2)


def test_dp_tp_prediction() -> None:
    """Two TP groups run different prompts and use independent leaders."""
    _qwen_case(cp_size=1)


def _v41_recipe(directory, device):
    tiny = make_config(directory)
    assets = Path(tiny.v41_engram_assets_path)
    values = json.loads(assets.read_text(encoding="utf-8"))
    values.update(source_model_type="deepseek_v41", bucket_base=16)
    assets.write_text(json.dumps(values), encoding="utf-8")
    dims = tiny.to_dict()
    # The V4 backbone is homogeneous. CSA2 selects the actual layers via v41_compress_ratios.
    dims.pop("layer_types")
    dims.update(v41_engram_head_dim=4)
    cfg = load_training_config(_MODELS / "deepseek_v41/recipe/train_deepseek_v41_online.yaml")
    cfg.model_init_dtype = "float32" if device.type == "cpu" else "bfloat16"
    cfg.model = cfg.model.replace(config=dims, engram_assets_path=str(assets), config_path=None,
                                  build_options={}, torch_dtype=cfg.model_init_dtype)
    cfg.ops = dict.fromkeys(("dsa_indexer", "dsa_indexer_kl", "deepseek_sparse_attention", "mhc_post",
                             "sinkhorn", "moe_router", "grouped_matmul", "swiglu"), "native")
    cfg.activation_checkpoint = None
    cfg.accelerator.cp_size = cfg.accelerator.ep_size = 2
    cfg.accelerator.vp_size = cfg.fsdp_config.dp_shard_size = 1
    return cfg


def test_v41_cp_ep_prediction() -> None:
    """Restore a replicated DCP into expert shards, preserving packed row boundaries."""
    device, backend = _device()
    torch.manual_seed(19)
    with TemporaryDirectory() as directory:
        cfg = _v41_recipe(directory, device)
        with ops.use_backends(cfg.ops):
            setup = DistributedSetup.from_config(cfg, MeshContext(), strategy_enabled=False)
            model = model_builder(cfg)(distributed_setup=setup)
            dist.init_process_group(backend)
            try:
                roots = [directory]
                dist.broadcast_object_list(roots, src=0)
                cfg.checkpoint.checkpoint_dir = roots[0]
                save({"model": model.state_dict()}, checkpoint_id=str(Path(roots[0]) / "global_step_1"))
                del model
                reference = build_predictor(cfg, tokenizer=_Tokenizer(), batch_size=2)
                predictor = build_predictor(cfg, parallel=True, tokenizer=_Tokenizer(), batch_size=2)
                assert predictor.model.model.layers[0].mlp.experts.gate_up_proj.shape[0] == 4
                prompts = ["1 2 3 4 5 6 7", "8 7 6 5 4 3 2"]
                _check_scores(reference, predictor, prompts)
                settings = {"max_new_tokens": 3, "do_sample": False, "eos_token_id": None}
                requests = [*prompts, "1 2 3 4 5 6 7 8 9"]
                assert predictor.predict(requests, **settings) == reference.predict(requests, **settings)
            finally:
                destroy_process_group()
