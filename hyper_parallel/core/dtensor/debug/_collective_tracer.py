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
"""Tracer for the collective communication operations of core.dtensor."""
import threading
from typing import Any, Callable, Dict, List

from hyper_parallel.core.dtensor import _utils

# Collective functions in hyper_parallel.core.dtensor._utils to intercept.
_COLLECTIVE_METHODS = (
    "differentiable_all_gather_concat",
    "differentiable_all_to_all",
    "differentiable_all_reduce",
    "differentiable_reduce_scatter",
    "differentiable_all_to_all_single",
    "differentiable_all_to_all_single_async",
)


class _PatchChain:
    """Per-name stack of active wrappers shared by all tracers.

    Attributes:
        original: Raw ``_utils`` function saved before the first patch.
        wrappers: Active wrappers ordered outermost-first, innermost-last.
    """

    __slots__ = ("original", "wrappers")

    def __init__(self, original: Callable) -> None:
        """Record the raw function and start with an empty stack.

        Args:
            original: Raw ``_utils`` function saved before the first patch.
        """
        self.original = original
        self.wrappers: List[Callable] = []


# One chain per patched name, shared by every tracer. Keeping the stack
# module-level is what makes an out-of-order uninstall recoverable: each
# uninstall removes only its own wrapper and the slot falls back to the
# next active wrapper (or the raw function) regardless of exit order.
_chains: Dict[str, _PatchChain] = {}


def _make_wrapper(chain: _PatchChain, cb: Callable, mname: str) -> Callable:
    """Build a wrapper that resolves the layer below itself at call time.

    Resolving dynamically instead of closing over the current slot value
    keeps an already-uninstalled outer tracer's callback out of the chain.

    Args:
        chain: Shared stack this wrapper joins on install.
        cb: Callback invoked after the wrapped collective returns.
        mname: Patched ``_utils`` attribute name.

    Returns:
        A callable forwarding to the next active wrapper (or the raw
        function), then notifying ``cb`` with the result.
    """
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        """Call the collective below, then notify the callback.

        A callback failure must never break the collective, so it is
        swallowed and the original result returned untouched.
        """
        try:
            idx = chain.wrappers.index(wrapper)
        except ValueError:
            # Uninstalled between scheduling and execution; bypass tracing.
            return chain.original(*args, **kwargs)
        below = chain.wrappers[idx - 1] if idx else chain.original
        result = below(*args, **kwargs)
        try:
            cb(mname, args, kwargs, result)
        except Exception:  # pylint: disable=W0703
            pass  # Never break production logic
        return result
    return wrapper


class CollectiveTracer:
    """Intercepts core.dtensor collective operations via monkey-patching.

    Args:
        on_collective_call: Callback invoked after each collective with
            ``(method_name, args, kwargs, result)``.
    """

    _patch_lock = threading.Lock()

    def __init__(self, on_collective_call: Callable) -> None:
        """Record the callback and start with nothing patched.

        Args:
            on_collective_call: Callback invoked after each collective with
                ``(method_name, args, kwargs, result)``.
        """
        self._callback = on_collective_call
        self._wrappers: Dict[str, Callable] = {}

    def install(self) -> None:
        """Replace the ``_utils`` collective functions with tracing wrappers.

        Names in :data:`_COLLECTIVE_METHODS` that ``_utils`` does not define are
        skipped, so a missing collective degrades to no tracing rather than an
        error. Nesting another tracer stacks wrappers on a shared chain instead
        of replacing them, so every uninstall restores exactly its own layer.
        """
        with self._patch_lock:
            for name in _COLLECTIVE_METHODS:
                if not hasattr(_utils, name):
                    continue
                chain = _chains.get(name)
                if chain is None:
                    # First patch on this name: save the raw function.
                    chain = _PatchChain(getattr(_utils, name))
                    _chains[name] = chain
                wrapper = _make_wrapper(chain, self._callback, name)
                self._wrappers[name] = wrapper
                chain.wrappers.append(wrapper)
                setattr(_utils, name, wrapper)

    def uninstall(self) -> None:
        """Restore the ``_utils`` collective functions this tracer wrapped.

        Only the wrappers this tracer installed are removed from the shared
        chain, so uninstall order never matters: exiting an outer tracer
        first still lets the inner tracer's uninstall reach the raw function,
        and the outer tracer's callback stops firing immediately.
        """
        with self._patch_lock:
            for name, wrapper in self._wrappers.items():
                chain = _chains.get(name)
                if chain is None:
                    continue
                try:
                    chain.wrappers.remove(wrapper)
                except ValueError:
                    continue
                # Restore the slot only while our wrapper is the one installed.
                if getattr(_utils, name, None) is wrapper:
                    if chain.wrappers:
                        setattr(_utils, name, chain.wrappers[-1])
                    else:
                        setattr(_utils, name, chain.original)
                        _chains.pop(name)
            self._wrappers.clear()
