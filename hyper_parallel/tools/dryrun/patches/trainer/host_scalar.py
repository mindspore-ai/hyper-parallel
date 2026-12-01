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
"""Training-flow host-scalar shim and token-count binding for FakeTensors."""

from contextlib import AbstractContextManager, contextmanager
from typing import Any, Callable, Dict, Iterator, Mapping

import torch
from torch.overrides import TorchFunctionMode


class FakeHostScalarShim(AbstractContextManager):
    """Resolve host-scalar reads on FakeTensors with probe-derived values.

    The Trainer step loop reads host scalars (``loss.item()``, token counts for
    gradient normalization, ``grad_norm.item()``). This scope resolves scalar
    reads on FakeTensors to probe-known values when registered and ``0.0``
    otherwise; real tensors pass through unchanged.
    """

    def __init__(self) -> None:
        """Create the scope without activating it."""
        resolve = self._resolve
        resolve_scalar = self._resolve_scalar

        class _Mode(TorchFunctionMode):
            """Intercept host-scalar reads before FakeTensor rejects them."""

            def __torch_function__(self, func, types, args=(), kwargs=None):
                del types
                kwargs = kwargs or {}
                if args and hasattr(args[0], "fake_mode"):
                    name = getattr(func, "__name__", "")
                    if func is torch.Tensor.item:
                        return resolve_scalar(args[0])
                    if name == "__float__":
                        return float(resolve(args[0]))
                    if name in ("__int__", "__index__"):
                        return int(resolve(args[0]))
                    if name == "__bool__":
                        return bool(resolve(args[0]))
                return func(*args, **kwargs)

        self._mode = _Mode()
        self._known: Dict[int, float] = {}

    def register(self, tensor: Any, value: float) -> None:
        """Pin a probe-derived host value onto one FakeTensor identity.

        Args:
            tensor: FakeTensor whose host reads are resolved.
            value: Probe-observed host value for ``tensor``.
        """
        self._known[id(tensor)] = float(value)

    def clear(self) -> None:
        """Forget pinned values from a consumed batch before ids are reused."""
        self._known.clear()

    def _resolve(self, tensor: Any) -> float:
        """Return the pinned value for ``tensor``, or zero otherwise."""
        return self._known.get(id(tensor), 0.0)

    def _resolve_scalar(self, tensor: Any) -> Any:
        """Return the pinned value cast to the tensor's Python scalar type."""
        value = self._resolve(tensor)
        if tensor.dtype is torch.bool:
            return bool(value)
        if not tensor.is_floating_point() and not tensor.is_complex():
            return int(value)
        return float(value)

    def __enter__(self) -> "FakeHostScalarShim":
        """Activate scalar interception."""
        self._mode.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        """Deactivate scalar interception."""
        self._mode.__exit__(exc_type, exc_value, traceback)
        return False


@contextmanager
def token_count_scalar_context(
        get_token_counts: Callable[[], Mapping[str, int]],
        scalar_shim: FakeHostScalarShim,
) -> Iterator[None]:
    """Bind real CPU token counts onto fake scalar outputs of ``count_loss_token``.

    Args:
        get_token_counts: Zero-argument callable returning the active batch's
            CPU-derived token count mapping.
        scalar_shim: Active :class:`FakeHostScalarShim` receiving the pinned counts.
    """
    # Lazy import keeps FakeHostScalarShim usable without optional trainer/transformers deps.
    from hyper_parallel.trainer import base as base_module  # pylint: disable=import-outside-toplevel
    from hyper_parallel.trainer import text_trainer as text_trainer_module  # pylint: disable=import-outside-toplevel
    from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token  # pylint: disable=import-outside-toplevel

    original_base_count = base_module.count_loss_token
    original_text_count = text_trainer_module.count_loss_token

    def counted(batches: Any) -> dict:
        """Recompute fake count tensors, then pin their real CPU host values."""
        result = count_loss_token(batches)
        known = get_token_counts()
        for name, tensor in result.items():
            if hasattr(tensor, "fake_mode") and name in known:
                scalar_shim.register(tensor, known[name])
        return result

    base_module.count_loss_token = counted
    text_trainer_module.count_loss_token = counted
    try:
        yield
    finally:
        base_module.count_loss_token = original_base_count
        text_trainer_module.count_loss_token = original_text_count


__all__ = [
    "FakeHostScalarShim",
    "token_count_scalar_context",
]
