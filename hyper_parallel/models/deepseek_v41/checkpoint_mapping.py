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
"""DeepSeek-V4.1 weight mapping and cropped checkpoint loading."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors import safe_open

from hyper_parallel.components.checkpoint.quantized_hf_storage import validate_quantization_config

if TYPE_CHECKING:
    from transformers import PreTrainedModel
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config


# Keep decoder renames scoped to text layers; vision MLP packing is converted separately.
_V41_RENAMES = (
    ('^embed\\.weight$', 'embed_tokens.weight'),
    ('^head\\.weight$', 'lm_head.weight'),
    ('^norm\\.weight$', 'norm.weight'),
    ('^hc_head_fn$', 'hc_head.hc_fn'),
    ('^hc_head_base$', 'hc_head.hc_base'),
    ('^hc_head_scale$', 'hc_head.hc_scale'),
    ('^layers\\.(\\d+)\\.attn_norm\\.', 'layers.\\1.input_layernorm.'),
    ('^layers\\.(\\d+)\\.ffn_norm\\.', 'layers.\\1.post_attention_layernorm.'),
    ('^layers\\.(\\d+)\\.hc_attn_fn$', 'layers.\\1.attn_hc.fn'),
    ('^layers\\.(\\d+)\\.hc_attn_base$', 'layers.\\1.attn_hc.base'),
    ('^layers\\.(\\d+)\\.hc_attn_scale$', 'layers.\\1.attn_hc.scale'),
    ('^layers\\.(\\d+)\\.hc_ffn_fn$', 'layers.\\1.ffn_hc.fn'),
    ('^layers\\.(\\d+)\\.hc_ffn_base$', 'layers.\\1.ffn_hc.base'),
    ('^layers\\.(\\d+)\\.hc_ffn_scale$', 'layers.\\1.ffn_hc.scale'),
    ('^layers\\.(\\d+)\\.attn\\.', 'layers.\\1.self_attn.'),
    ('^layers\\.(\\d+)\\.ffn\\.', 'layers.\\1.mlp.'),
    ('^layers\\.(\\d+)\\.self_attn\\.attn_sink$', 'layers.\\1.self_attn.sinks'),
    ('^layers\\.(\\d+)\\.self_attn\\.indexer\\.wq_b\\.', 'layers.\\1.self_attn.indexer.q_b_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.wq_a\\.', 'layers.\\1.self_attn.q_a_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.wq_b\\.', 'layers.\\1.self_attn.q_b_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.wkv\\.', 'layers.\\1.self_attn.kv_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.wo_a\\.', 'layers.\\1.self_attn.o_a_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.wo_b\\.', 'layers.\\1.self_attn.o_b_proj.'),
    ('^layers\\.(\\d+)\\.self_attn\\.q_norm\\.', 'layers.\\1.self_attn.q_a_norm.'),
    ('^layers\\.(\\d+)\\.mlp\\.shared_experts\\.w1\\.', 'layers.\\1.mlp.shared_experts.gate_proj.'),
    ('^layers\\.(\\d+)\\.mlp\\.shared_experts\\.w2\\.', 'layers.\\1.mlp.shared_experts.down_proj.'),
    ('^layers\\.(\\d+)\\.mlp\\.shared_experts\\.w3\\.', 'layers.\\1.mlp.shared_experts.up_proj.'),
)


def build_deepseek_v41_checkpoint_mapping() -> list[Any]:
    """Build model-owned V4.1 names using Transformers conversion operators.

    Upstream V4 rules may rename arbitrary ``.attn.``, ``.norm.`` and router
    biases. V4.1 retains those native names in vision, compressors and gates,
    so its mapping must not depend on upstream V4 pattern spelling or scope.

    Returns:
        Fresh name transforms and expert merge operations for the native model.
    """
    try:
        # Family registration is lazy and remains usable without Transformers installed.
        from transformers.core_model_loading import (  # pylint: disable=import-outside-toplevel
            Chunk,
            Concatenate,
            MergeModulelist,
            WeightConverter,
            WeightRenaming,
        )
    except ImportError:
        return []

    mapping = [WeightRenaming(source, target) for source, target in _V41_RENAMES]
    mapping.extend([
        # Suffix matching retains each vision block's prefix during one-to-many conversion.
        WeightConverter(
            source_patterns=r"mlp\.w1\.weight$",
            target_patterns=["mlp.gate_proj.weight", "mlp.up_proj.weight"],
            operations=[Chunk(dim=0)],
        ),
        WeightRenaming(r"mlp\.w2\.weight$", "mlp.down_proj.weight"),
        WeightConverter(
            source_patterns=["mlp.experts.*.w1.weight", "mlp.experts.*.w3.weight"],
            target_patterns="mlp.experts.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns="mlp.experts.*.w2.weight",
            target_patterns="mlp.experts.down_proj",
            operations=[MergeModulelist(dim=0)],
        ),
    ])
    return mapping



def register_deepseek_v41_checkpoint_mapping() -> bool:
    """Register mappings for the production V4.1 classes."""
    try:
        from transformers.conversion_mapping import (  # pylint: disable=C0415
            register_checkpoint_conversion_mapping,
        )
    except ImportError:
        return False

    mapping = build_deepseek_v41_checkpoint_mapping()
    register_checkpoint_conversion_mapping("deepseek_v41", mapping, overwrite=True)
    register_checkpoint_conversion_mapping(
        "DeepseekV41ForCausalLM",
        mapping,
        overwrite=True,
    )
    # The root mapping already covers this nested base model. Registering an
    # empty class-specific mapping prevents its translated DeepseekV4Config
    # from adding a second, V4-only scoped conversion pipeline.
    register_checkpoint_conversion_mapping(
        "DeepseekV41Model",
        [],
        overwrite=True,
    )
    return True


def load_hf_weights(
        config: DeepseekV4Config, pretrained_path: str, *, verify_hf_weights: str | None = None, **kwargs: Any,
) -> PreTrainedModel:
    """Load the selected text/vision prefix through the shared HF checkpointer.

    Args:
        config: Configuration with the retained layer roles and dimensions.
        pretrained_path: Local directory containing the released weights and index.
        verify_hf_weights: Optional verification report directory.
        **kwargs: Model construction and distributed options for the shared loader.

    Returns:
        The initialized model with the selected checkpoint weights.
    """
    # Model registration imports checkpoint mappings without the optional Transformers runtime.
    from hyper_parallel.models._transformers import HyperAutoModelForCausalLM  # pylint: disable=C0415

    source = Path(pretrained_path).expanduser().resolve()
    official = json.loads((source / "config.json").read_text(encoding="utf-8"))
    _validate_pretrained_dimensions(config, official)
    quantization = official.get("quantization_config")
    if quantization:
        validate_quantization_config(quantization)
        config.quantization_config = quantization
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    vision_layers = config.v41_vision_num_hidden_layers if config.v41_vision_enabled else 0
    names = select_layer_crop_parameters(list(index["weight_map"]),
                                         text_layers=config.num_hidden_layers, vision_layers=vision_layers)
    names.extend(name for name in ("hc_head_fn", "hc_head_base", "hc_head_scale") if name in index["weight_map"])
    if not config.v41_vision_enabled:
        names = [name for name in names if not name.endswith(".bias_vl")]
    if not names:
        raise ValueError("No checkpoint parameters match the requested validation model")
    selected = {name: index["weight_map"][name] for name in names}
    for name in names:
        if name.endswith("weight"):
            for suffix in ("scale", "weight_scale_inv"):
                scale_name = name[:-6] + suffix
                if scale_name in index["weight_map"]:
                    selected[scale_name] = index["weight_map"][scale_name]
    with tempfile.TemporaryDirectory(prefix="deepseek_v41_validation_hf_") as temporary:
        view = Path(temporary)
        config.save_pretrained(view)
        _write_hf_crop_index(source, view, selected, quantization)
        return HyperAutoModelForCausalLM.from_pretrained(
            str(view), verify_hf_weights=verify_hf_weights, **kwargs)


def _validate_pretrained_dimensions(config: DeepseekV4Config, source: dict[str, Any]) -> None:
    """Reject incompatible parameter crops before reading any weight payload."""
    text = source["text_config"]
    for name in ("hidden_size", "moe_intermediate_size", "num_attention_heads", "q_lora_rank", "o_lora_rank",
                 "index_n_heads"):
        actual = getattr(config, name)
        if actual != text[name]:
            raise ValueError(f"HF weight loading requires released {name}: expected {text[name]}, got {actual}")
    if config.num_local_experts != text["n_routed_experts"]:
        raise ValueError("HF weight loading requires the released num_routed_experts")
    if config.v41_dspark_depth or hasattr(config, "v41_validation_reindex_remap"):
        raise ValueError("HF weight loading does not support DSpark or remapped validation indexers")
    if config.v41_engram_layer_ids:
        # Keep model registration independent of the optional tokenizer and Transformers runtime.
        from hyper_parallel.models.deepseek_v41.engram_assets import _released_engram_assets  # pylint: disable=C0415

        _released_engram_assets(
            source, config.v41_engram_assets_path, allow_padding=True,
        )
    if config.v41_vision_enabled:
        for name in ("hidden_size", "intermediate_size", "num_attention_heads"):
            if getattr(config, f"v41_vision_{name}") != source["vision_config"][name]:
                raise ValueError(f"HF weight loading requires released vision {name}")


def select_layer_crop_parameters(
        names: list[str], *, text_layers: int = 1, vision_layers: int = 2,
) -> list[str]:
    """Select native HF parameter names for the same prefix and global modules.

    Args:
        names: Parameter names from the source HF checkpoint index.
        text_layers: Number of decoder prefix layers to retain.
        vision_layers: Number of visual prefix layers to retain.

    Returns:
        Source names belonging to retained layers and required global modules.
    """
    selected = []
    global_names = {"embed.weight", "head.weight", "norm.weight"}
    for name in names:
        if name.endswith((".scale", ".weight_scale_inv")):
            continue
        parts = name.split(".")
        if name in global_names:
            selected.append(name)
        elif len(parts) > 2 and parts[0] == "layers" and int(parts[1]) < text_layers:
            selected.append(name)
        elif vision_layers > 0:
            if name.startswith(("aligner.", "image_")):
                selected.append(name)
            elif name.startswith("vision.blocks."):
                if int(parts[2]) < vision_layers:
                    selected.append(name)
            elif name.startswith("vision."):
                selected.append(name)
    return selected


def _write_hf_crop_index(source: Path, view: Path, selected: dict[str, str], quantization: Any) -> None:
    """Link selected source shards and record their physical tensor byte sizes."""
    by_shard: dict[str, list[str]] = {}
    for name, shard in selected.items():
        by_shard.setdefault(shard, []).append(name)
    total_size = 0
    for number, (shard, shard_names) in enumerate(by_shard.items()):
        path = (source / shard).resolve()
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for name in shard_names:
                tensor_slice = reader.get_slice(name)
                dtype = tensor_slice.get_dtype()
                if not quantization and dtype not in ("BF16", "F32"):
                    raise ValueError(f"Expected BF16/FP32 source parameter: {name}")
                bytes_per_element = {"BF16": 2, "F32": 4}.get(dtype, 1)
                total_size += math.prod(tensor_slice.get_shape()) * bytes_per_element
        link = view / f"source-{number:05d}.safetensors"
        link.symlink_to(path)
        for name in shard_names:
            selected[name] = link.name
    (view / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": selected}), encoding="utf-8")


__all__ = [
    "build_deepseek_v41_checkpoint_mapping",
    "load_hf_weights",
    "register_deepseek_v41_checkpoint_mapping",
    "select_layer_crop_parameters",
]
