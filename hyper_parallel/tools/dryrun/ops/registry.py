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
"""Standard FakeTensor kernel registration flow for dry-run.

This module owns the registration mechanism and diagnostics only; concrete
shape-only fake kernel implementations live in ``ops/fake_kernels.py`` or in
model-specific modules that call :func:`register_fake_op`.
"""

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


def _has_registered_op(op_name: str) -> bool:
    """Return whether ``namespace::operator`` is currently present on ``torch.ops``."""
    namespace_name, operator_name = op_name.split("::", 1)
    try:
        namespace = getattr(torch.ops, namespace_name, None)
        if namespace is None:
            return False
        return getattr(namespace, operator_name, None) is not None
    except RuntimeError as error:
        logger.debug("Operator namespace %s is unavailable: %s", namespace_name, error)
        return False


class DryRunOpRegistry:
    """Process-local registry for shape-only FakeTensor operator kernels."""

    def __init__(self) -> None:
        """Create an empty registry tied to the current process."""
        self._registered: set[str] = set()

    def register_fake(
            self,
            op_name: str,
            kernel: Optional[Callable[..., Any]] = None,
            *,
            allow_missing: bool = False,
            allow_existing: bool = False,
    ) -> Callable[..., Any]:
        """Register one FakeTensor kernel through ``torch.library.register_fake``.

        Args:
            op_name: Qualified operator name in ``namespace::operator`` form.
            kernel: Shape-only implementation, or ``None`` when used as a decorator.
            allow_missing: Skip silently when the operator is absent in this build.
            allow_existing: Skip silently when the vendor already registered a
                Meta/Fake kernel for ``op_name``.

        Returns:
            The registered kernel, or a decorator when ``kernel`` is omitted.
        """
        if not isinstance(op_name, str) or "::" not in op_name:
            raise ValueError("op_name must use the 'namespace::operator' form")

        def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
            """Register the decorated shape-only kernel and return it unchanged.

            Args:
                function: Shape-only kernel implementation.
            """
            if not callable(function):
                raise TypeError("FakeTensor kernel must be callable")
            if op_name in self._registered:
                return function
            if allow_missing and not _has_registered_op(op_name):
                logger.debug("Optional operator %s is unavailable", op_name)
                return function
            try:
                torch.library.register_fake(op_name)(function)
            except RuntimeError as error:
                if allow_missing and "does not exist" in str(error):
                    logger.debug("Optional operator %s is unavailable: %s", op_name, error)
                    return function
                if allow_existing:
                    logger.debug("FakeTensor kernel for %s already present: %s", op_name, error)
                    self._registered.add(op_name)
                    return function
                raise RuntimeError(
                    f"Unable to register dry-run kernel for {op_name!r}: {error}"
                ) from error
            self._registered.add(op_name)
            logger.info("Registered Dry-run FakeTensor kernel for %s", op_name)
            return function

        return decorator if kernel is None else decorator(kernel)

    def register_many(
            self,
            op_kernels: Mapping[str, Callable[..., Any]],
            *,
            allow_missing: bool = True,
            allow_existing: bool = True,
    ) -> None:
        """Batch-register a mapping of ``namespace::operator`` -> fake kernel.

        Args:
            op_kernels: Mapping from qualified operator names to shape-only kernels.
            allow_missing: Skip operators absent from the current backend build.
            allow_existing: Skip operators that already have a Meta/Fake kernel.
        """
        for op_name, kernel in op_kernels.items():
            self.register_fake(
                op_name,
                kernel,
                allow_missing=allow_missing,
                allow_existing=allow_existing,
            )

    @property
    def registered_ops(self) -> tuple[str, ...]:
        """Return registered operator names in sorted order for diagnostics."""
        return tuple(sorted(self._registered))


_REGISTRY = DryRunOpRegistry()
_PATCHED_LOADERS: set[tuple[int, str]] = set()


def get_dryrun_op_registry() -> DryRunOpRegistry:
    """Return the process-wide dry-run operator registry."""
    return _REGISTRY


def register_fake_op(
        op_name: str,
        kernel: Optional[Callable[..., Any]] = None,
        *,
        allow_missing: bool = False,
) -> Callable[..., Any]:
    """Register a custom FakeTensor kernel on the global dry-run registry.

    Args:
        op_name: Qualified operator name in ``namespace::operator`` form.
        kernel: Shape-only implementation, or ``None`` to use as a decorator.
        allow_missing: Skip silently when the vendor operator is absent.

    Returns:
        The registered kernel or a decorator when ``kernel`` is omitted.
    """
    return _REGISTRY.register_fake(op_name, kernel, allow_missing=allow_missing)


def register_fake_ops(
        op_kernels: Mapping[str, Callable[..., Any]],
        *,
        allow_missing: bool = True,
        allow_existing: bool = True,
) -> None:
    """Batch-register fake kernels on the global dry-run registry.

    Args:
        op_kernels: Mapping of ``namespace::operator`` to shape-only kernels.
        allow_missing: Skip operators absent from the current backend build.
        allow_existing: Skip operators that already provide a Meta/Fake kernel.
    """
    _REGISTRY.register_many(
        op_kernels,
        allow_missing=allow_missing,
        allow_existing=allow_existing,
    )


def register_lazy_op_loader(
        module: Any,
        attr_name: str,
        on_loaded: Callable[[], None],
) -> None:
    """Wrap a lazy operator loader so fake kernels register immediately after import.

    Args:
        module: Module owning the lazy loader attribute.
        attr_name: Attribute name of the lazy loader callable.
        on_loaded: Zero-argument callback registering fake kernels once loaded.
    """
    loader_key = (id(module), attr_name)
    if loader_key in _PATCHED_LOADERS:
        return
    loader = getattr(module, attr_name)

    @functools.wraps(loader)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        """Invoke the original loader, then register any newly loaded fake kernels."""
        result = loader(*args, **kwargs)
        on_loaded()
        return result

    if hasattr(loader, "cache_clear"):
        setattr(wrapped, "cache_clear", loader.cache_clear)
    if hasattr(loader, "cache_info"):
        setattr(wrapped, "cache_info", loader.cache_info)
    setattr(module, attr_name, wrapped)
    _PATCHED_LOADERS.add(loader_key)


def unsupported_operator_hint(error: BaseException) -> Optional[str]:
    """Return an actionable registration hint for an unsupported FakeTensor op.

    Args:
        error: Exception raised by the unsupported operator.

    Returns:
        Hint text, or ``None`` when the error is unrelated.
    """
    message = str(error)
    if "UnsupportedOperatorException" not in message and "unsupported operator" not in message.lower():
        return None
    return (
        f"{message}\n"
        "Dry-run could not derive this custom operator under FakeTensor.\n"
        "Register a shape-only kernel before running dry-run, for example:\n"
        "  from hyper_parallel.tools.dryrun import register_fake_op\n"
        "  @register_fake_op(\"custom::my_operator\")\n"
        "  def my_operator_fake(...):\n"
        "      return torch.empty_like(input_tensor)\n"
        "Import the defining module from the model integration code so registration runs.\n"
        "Registered ops: "
        f"{', '.join(_REGISTRY.registered_ops) or '<none>'}."
    )


__all__ = [
    "DryRunOpRegistry",
    "get_dryrun_op_registry",
    "register_fake_op",
    "register_fake_ops",
    "register_lazy_op_loader",
    "unsupported_operator_hint",
]
