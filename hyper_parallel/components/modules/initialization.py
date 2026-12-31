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
"""Declare how to initialize one logical tensor. Execution is deferred until materialization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["InitializationRule", "constant", "zeros", "ones", "normal", "uniform", "custom"]


@dataclass(frozen=True, kw_only=True)
class Constant:
    """Fill the target with a scalar."""

    value: float

    def __post_init__(self) -> None:
        if not isfinite(self.value):
            raise ValueError("Expected a finite initialization constant")


@dataclass(frozen=True, kw_only=True)
class Normal:
    """Draw a normal distribution with a given mean and standard deviation."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        if not isfinite(self.mean):
            raise ValueError("Expected a finite initialization mean")
        if not isfinite(self.std) or self.std < 0:
            raise ValueError("Expected a finite, non-negative standard deviation")


@dataclass(frozen=True, kw_only=True)
class Uniform:
    """Draw once from [low, high), optionally taking the logarithm of the result."""

    low: float
    high: float
    take_log: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.low) or not isfinite(self.high) or self.low >= self.high:
            raise ValueError("Expected finite, increasing uniform bounds")
        if self.take_log and self.low <= 0:
            raise ValueError("Logarithmic initialization requires a positive lower bound")


@dataclass(frozen=True, kw_only=True, eq=False)
class Custom:
    """Compare by declaration identity so arbitrary callables never run during conflict checks."""

    fn: Callable[[Tensor], Tensor | None]
    supports_dtensor: bool

    def __post_init__(self) -> None:
        if not callable(self.fn) or not isinstance(self.supports_dtensor, bool):
            raise TypeError("Expected an initializer callable and a boolean supports_dtensor flag")


InitializationRule = Union[Constant, Normal, Uniform, Custom]


def constant(*, value: float) -> Constant:
    """Declare a fill with the finite scalar value."""
    return Constant(value=value)


def zeros() -> Constant:
    """Declare a zero fill."""
    return constant(value=0.0)


def ones() -> Constant:
    """Declare a fill with ones."""
    return constant(value=1.0)


def normal(*, mean: float = 0.0, std: float = 1.0) -> Normal:
    """Declare a normal draw with the given mean and standard deviation."""
    return Normal(mean=mean, std=std)


def uniform(*, a: float = 0.0, b: float = 1.0, take_log: bool = False) -> Uniform:
    """Declare a draw from [a, b), optionally taking its natural logarithm after sampling."""
    return Uniform(low=a, high=b, take_log=take_log)


def custom(fn: Callable[[Tensor], Tensor | None], *, supports_dtensor: bool = False) -> Custom:
    """Defer an in-place initializer until the target has storage.

    Args:
        fn: Under no_grad, fill only the supplied tensor and return it or None.
            Use a function that captures no model or parameter references. Reuse
            the same declaration for tied names at the same priority.
        supports_dtensor: Opt in to receiving a DTensor with its global shape
            and placements. The function owns distributed correctness, including
            random draws. No gathering or local-shard fallback is performed.
    """
    return Custom(fn=fn, supports_dtensor=supports_dtensor)
