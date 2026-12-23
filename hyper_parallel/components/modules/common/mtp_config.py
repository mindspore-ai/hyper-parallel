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
"""Shared logical and physical MTP layer configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MTPConfig:
    """Construction settings shared by an MTP stack and its model-owned decoders."""

    num_layers: int | None = None
    share_parameters: bool = False
    # Stateful decoders declare which logical steps begin a fresh group.
    state_starts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Reject invalid depth and sharing flags before constructing a decoder."""
        depth = self.num_layers
        if depth is not None and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 0):
            raise ValueError("mtp_num_layers must be None or a nonnegative integer")
        if not isinstance(self.share_parameters, bool):
            raise ValueError("mtp_share_parameters must be a boolean")

    @property
    def layer_indices(self) -> tuple[int, ...]:
        """Map each logical prediction to its registered layer."""
        depth = self.num_layers or 0
        return (0,) * depth if self.share_parameters else tuple(range(depth))

    @property
    def physical_layers(self) -> int:
        """Count registered layers, keeping disabled stacks empty."""
        return 1 if self.share_parameters and self.num_layers else self.num_layers or 0

    @classmethod
    def from_model(cls, config: Any) -> MTPConfig:
        """Read the logical prediction depth and tying flag from the model.

        Args:
            config: Model config with the HP depth or the DeepSeek alias.
        """
        depth = getattr(config, "mtp_num_layers", None)
        if depth is None:
            depth = getattr(config, "num_nextn_predict_layers", None)
        return cls(depth, getattr(config, "mtp_share_parameters", False))

    def validate_decoder(self, decoder: MTPConfig) -> None:
        """Check the decoder requirements against the physical stack.

        Args:
            decoder: Settings declared by a component of a prediction layer.
        """
        if decoder.num_layers is not None and self.num_layers != decoder.num_layers:
            raise ValueError("mtp_num_layers disagrees with the decoder configuration")
        if self.share_parameters != decoder.share_parameters:
            raise ValueError("mtp_share_parameters disagrees with the decoder configuration")
