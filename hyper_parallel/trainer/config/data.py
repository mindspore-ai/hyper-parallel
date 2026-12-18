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
"""Model-assets, dataset and dataloader configuration sections.

Split from ``auto_models/trainer/config.py`` in stage 7 (05 §15.2.5);
class names, fields and defaults are unchanged.
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Optional, Union

from hyper_parallel.trainer.config.target import Target, _serialize_config_value


@dataclass
class ModelAssetsConfig:
    """Tokenizer and chat-template configuration for text datasets."""

    chat_template: Optional[Union[str, Target[Any]]] = None
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    tokenizer: Optional[Target[Any]] = None


@dataclass
class DatasetConfig:
    """Dataset target with its model assets and sample transform."""

    target: Target[Any]
    model_assets: Union[ModelAssetsConfig, Target[Any]] = field(default_factory=ModelAssetsConfig)
    data_transform: Optional[Target[Any]] = None
    training_mode: Optional[Literal["sft", "pretrain"]] = None

    def build(self, **runtime_kwargs: Any) -> Any:
        """Build the Dataset target with runtime Trainer arguments."""
        dataset = self.target.build(**runtime_kwargs)
        return dataset

    def __getattr__(self, name: str) -> Any:
        """Expose configured Dataset options through the wrapped target."""
        # __getattr__ runs for *missing* attributes. During copy/pickle
        # reconstruction the instance dict is still empty, so probing
        # "target" through normal attribute lookup would recurse forever.
        target = self.__dict__.get("target")
        if target is None:
            raise AttributeError(name)
        return getattr(target, name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize Dataset components in their compact nested YAML shape."""
        config = self.target.to_dict()
        config["model_assets"] = _serialize_config_value(self.model_assets)
        config["data_transform"] = _serialize_config_value(self.data_transform)
        if self.training_mode is not None:
            config["training_mode"] = self.training_mode
        return config


@dataclass
class DataLoaderConfig:
    """DataLoader target and its text-batch assembly components.

    ``load_balance=None`` retains the native loader. A mapping, including an
    empty one, enables distributed balancing with those configuration options.
    """

    internal_options: ClassVar[frozenset[str]] = frozenset({
        "num_workers", "pin_memory", "prefetch_factor", "drop_last", "save_by_idx",
    })

    target: Target[Any]
    collate_fn: Optional[Target[Any]] = None
    get_batch: Optional[Target[Any]] = None
    cost_model: Optional[Target[Any]] = None
    balancing_algorithm: Optional[Target[Any]] = None
    load_balance: Optional[dict[str, Any]] = None
    sampler_type: Literal["single", "cyclic"] = "single"
    data_rearrange_map: Any = None
    data_sharding: bool = False
    use_background_prefetcher: bool = False
    background_prefetch_depth: int = 1

    def __post_init__(self) -> None:
        """Prevent unbounded or fractional prefetch queues."""
        if type(self.background_prefetch_depth) is not int or self.background_prefetch_depth < 1:
            raise ValueError("background_prefetch_depth must be a positive integer")

    def build(self, **runtime_kwargs: Any) -> Any:
        """Build the DataLoader target with runtime Dataset arguments."""
        return self.target.build(**runtime_kwargs)

    def __getattr__(self, name: str) -> Any:
        """Expose configured DataLoader options through the wrapped target."""
        # See DatasetConfig.__getattr__: guard the not-yet-initialized state
        # reached during copy/pickle reconstruction.
        target = self.__dict__.get("target")
        if target is None:
            raise AttributeError(name)
        return getattr(target, name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize components in their compact nested YAML shape."""
        # Constructor defaults must not become user options after a config round trip.
        config = {name: value for name, value in self.target.to_dict().items() if name not in self.internal_options}
        config["collate_fn"] = _serialize_config_value(self.collate_fn)
        config["get_batch"] = _serialize_config_value(self.get_batch)
        config["cost_model"] = _serialize_config_value(self.cost_model)
        config["balancing_algorithm"] = _serialize_config_value(self.balancing_algorithm)
        if self.load_balance is not None:
            config["load_balance"] = _serialize_config_value(self.load_balance)
        config["sampler_type"] = self.sampler_type
        config["data_rearrange_map"] = _serialize_config_value(self.data_rearrange_map)
        config["data_sharding"] = self.data_sharding
        config["use_background_prefetcher"] = self.use_background_prefetcher
        if self.background_prefetch_depth != 1:
            config["background_prefetch_depth"] = self.background_prefetch_depth
        return config
