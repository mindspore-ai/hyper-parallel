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
"""Training-flow patch deferring model weight materialization during dry-run."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from torch import nn
from torch._subclasses.fake_tensor import unset_fake_temporarily


_DEFER_MODEL_MATERIALIZATION: ContextVar[bool] = ContextVar(
    "dryrun_defer_model_materialization",
    default=False,
)


@contextmanager
def model_build_context() -> Iterator[None]:
    """Build a model without materializing weights or reading device storage."""
    token = _DEFER_MODEL_MATERIALIZATION.set(True)
    try:
        yield
    finally:
        _DEFER_MODEL_MATERIALIZATION.reset(token)


def is_model_materialization_deferred() -> bool:
    """Return whether the current model build is owned by dry-run."""
    return _DEFER_MODEL_MATERIALIZATION.get()


def install_model_build_patches() -> None:
    """Patch AutoModel/model_builder to skip weight loading under dry-run."""
    # Lazy import avoids pulling optional transformers dependencies when dry-run
    # only exercises non-model components (e.g. optimizer or memory unit tests).
    from hyper_parallel.models._transformers import auto_model, model_builder  # pylint: disable=import-outside-toplevel

    if getattr(model_builder, "_dryrun_model_build_patched", False):
        return

    original_materialize = model_builder._materialize_and_load_model
    original_init_context = auto_model._model_init_context

    def materialize_without_storage(model: nn.Module, **kwargs: Any) -> nn.Module:
        """Skip weight materialization while the deferral scope is active."""
        if is_model_materialization_deferred():
            return model
        return original_materialize(model, **kwargs)

    def model_init_context(is_meta_device: bool) -> Any:
        """Enter shape-only meta init context inside the deferral scope."""
        if not is_model_materialization_deferred():
            return original_init_context(is_meta_device)

        # Keep transformers imports scoped here so non-model tests never pull
        # optional imaging dependencies into the process.
        from transformers.modeling_utils import ContextManagers  # pylint: disable=import-outside-toplevel
        from hyper_parallel import init_empty_weights  # pylint: disable=import-outside-toplevel

        try:
            from transformers.modeling_utils import no_init_weights  # pylint: disable=import-outside-toplevel
        except ImportError:
            from transformers.initialization import no_init_weights  # pylint: disable=import-outside-toplevel

        contexts = [unset_fake_temporarily(), no_init_weights(), init_empty_weights()]
        return ContextManagers(contexts)

    model_builder._materialize_and_load_model = materialize_without_storage
    model_builder.model_build_context = model_build_context
    model_builder.is_model_materialization_deferred = is_model_materialization_deferred
    auto_model._model_init_context = model_init_context
    model_builder._dryrun_model_build_patched = True


__all__ = [
    "install_model_build_patches",
    "is_model_materialization_deferred",
    "model_build_context",
]
