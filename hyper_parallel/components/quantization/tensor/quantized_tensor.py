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
"""Logical PyTorch wrapper for low-precision physical storage."""

from math import prod
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

import torch

if TYPE_CHECKING:
    from hyper_parallel.core.fully_shard.extension import FSDPGatherContext


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Build contiguous strides without allocating logical tensor storage."""

    if not shape:
        return ()
    strides = [1]
    for dimension in reversed(shape[1:]):
        strides.append(strides[-1] * dimension)
    return tuple(reversed(strides))


class QuantizedTensor(torch.Tensor):
    """Expose quantized storage through a logical PyTorch Tensor wrapper."""

    _hp_fsdp_extension = True
    weight_quantization_context = None
    fsdp_forward_direction = "row"
    fsdp_payload_names = ("row_data", "row_scale", "col_data", "col_scale")

    def directional_view(self, *, rowwise: bool, colwise: bool) -> "QuantizedTensor":
        """Select compute directions without mutating persistent weight buffers.

        Args:
            rowwise: Require row-wise data and scale.
            colwise: Require column-wise data and scale.
        """
        view = self._new_with_transformed_data(lambda value: value, requires_grad=False)
        view.update_usage(rowwise=rowwise, colwise=colwise)
        return view

    def grouped_view(self, num_groups: int, *, rowwise: bool) -> "QuantizedTensor":
        """Expose a flat persistent weight as complete groups for one GMM direction.

        Args:
            num_groups: Number of local groups in the flat output dimension.
            rowwise: Select row buffers for True and column buffers for False.

        Returns:
            A temporary [groups, outputs per group, inputs] computation tensor.
        """
        if self.ndim != 2 or not isinstance(num_groups, int) or isinstance(num_groups, bool) or num_groups <= 0:
            raise ValueError("grouped_view requires a flat matrix and a positive integer group count")
        rows, remainder = divmod(self.shape[0], num_groups)
        if remainder or not rows:
            raise ValueError("Flat weight rows must be divisible into nonempty groups")
        data, scale = (self.row_data, self.row_scale) if rowwise else (self.col_data, self.col_scale)
        if data is None or scale is None:
            raise ValueError("Missing grouped projection weight buffers for the requested direction")
        shape = (num_groups, rows, self.shape[1])
        scale = self._grouped_scale(scale, shape, rowwise)
        direction = "row" if rowwise else "col"
        return type(self)(
            shape, self.dtype, quantizer=self.quantizer, requires_grad=self.requires_grad,
            **{f"{direction}_data": data.reshape(shape).contiguous(), f"{direction}_scale": scale.contiguous()},
        )

    def _grouped_scale(self, scale: torch.Tensor, shape: tuple[int, int, int], rowwise: bool) -> torch.Tensor:
        """Map the flat weight scale to the format's grouped layout."""
        raise TypeError(f"Unsupported grouped weight type {type(self).__name__}")

    def current_weight(self) -> "QuantizedTensor":
        """Resolve this weight view against the FSDP-refreshed source object."""
        source = getattr(self, "_weight_source", self)
        return source.transpose(-2, -1) if getattr(self, "_weight_transposed", False) else source

    def _transpose_weight_view(self, view: "QuantizedTensor") -> "QuantizedTensor":
        """Retain the source identity while exchanging row and column views."""
        # Both wrappers belong to this class; these links are internal view metadata.
        # pylint: disable=protected-access
        view._weight_source = getattr(self, "_weight_source", self)
        view._weight_transposed = not getattr(self, "_weight_transposed", False)
        return view

    def fsdp_gather_names(self, context: "FSDPGatherContext") -> tuple[str, ...]:
        """Select all physical payloads needed until the next reshard.

        Args:
            context: Target phase, storage lifetime and recomputation policy.
        """
        if (len(self.fsdp_payload_names) == 2
                or not context.reshard_after_forward
                or (context.phase == "backward" and getattr(self, "fsdp_full_recompute", None) is not False)):
            return self.fsdp_payload_names
        direction = self.fsdp_forward_direction
        if context.phase == "backward":
            direction = "col" if direction == "row" else "row"
        return tuple(name for name in self.fsdp_payload_names if name.startswith(direction))

    @staticmethod
    def physical_shapes(shape: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        """Return format-specific payload shapes for a logical weight shape.

        Args:
            shape: Logical model weight shape.
        """
        raise NotImplementedError("This quantized format does not implement FSDP payload geometry")

    @staticmethod
    def _payload_for_transport(name: str, value: torch.Tensor) -> torch.Tensor:
        """Select the storage axis order carried by the byte transport."""
        del name
        return value

    def fsdp_pre_all_gather(
        self, context: "FSDPGatherContext",
    ) -> tuple[torch.Tensor, tuple]:
        """Pad and pack the requested physical payloads into one byte buffer.

        Args:
            context: Logical full and padded shard geometry.
        """
        padded_shapes = self.physical_shapes(context.padded_shard_shape)
        full_shapes = self.physical_shapes(context.shape)
        names, inputs, dtypes = [], [], []
        required = self.fsdp_gather_names(context)
        payload_shapes = []
        for name, padded_shape, full_shape in zip(self.fsdp_payload_names, padded_shapes, full_shapes):
            if name not in required:
                continue
            names.append(name)
            payload_shapes.append((padded_shape, full_shape))
            value = getattr(self, name)
            dtypes.append(value.dtype)
            # Pad the byte view since some devices cannot zero-fill FP8 tensors.
            wire = self._payload_for_transport(name, value).contiguous().view(torch.uint8).view(-1)
            if tuple(value.shape) != padded_shape:
                padded = wire.new_zeros(prod(padded_shape) * value.element_size())
                padded[:wire.numel()].copy_(wire)
                wire = padded
            inputs.append(wire)
        metadata = (tuple(names), tuple(payload_shapes), context.shape, tuple(dtypes), context.world_size)
        return torch.cat(inputs), metadata

    def _gathered_payloads(self, payloads: dict, out: Optional["QuantizedTensor"]) -> dict:
        """Map gathered payloads to constructor fields."""
        del out
        return payloads

    def fsdp_post_all_gather(
        self, gathered: torch.Tensor, metadata: tuple, *, out: Optional["QuantizedTensor"] = None,
    ) -> "QuantizedTensor":
        """Unpack rank-major bytes and rebuild or refresh the stable full weight.

        Args:
            gathered: Completed flat byte communication buffer.
            metadata: Payload geometry and dtypes returned by fsdp_pre_all_gather.
            out: Existing full weight whose identity must be preserved.
        """
        names, payload_shapes, logical_shape, dtypes, world_size = metadata
        rank_buffers = gathered.view(world_size, -1)
        buffers = out._fsdp_gather_buffers if out is not None else []  # pylint: disable=protected-access
        payloads = {}
        offset = 0
        for name, (padded_shape, full_shape), dtype in zip(names, payload_shapes, dtypes):
            local_numel = prod(padded_shape)
            numel = local_numel * world_size
            buffer = next((value for value in buffers if value.dtype == dtype and value.numel() == numel
                           and value.untyped_storage().nbytes() == 0), None)
            if buffer is None:
                buffer = torch.empty(numel, dtype=dtype, device=gathered.device)
                buffers.append(buffer)
            else:
                buffer.untyped_storage().resize_(numel * buffer.element_size())
            byte_count = local_numel * buffer.element_size()
            # Refill saved backward storage without reporting an in-place weight update.
            with torch.autograd._unsafe_preserve_version_counter(buffer):  # pylint: disable=protected-access
                buffer.view(torch.uint8).view(world_size, byte_count).copy_(
                    rank_buffers[:, offset:offset + byte_count])
            offset += byte_count
            payload = buffer.view(-1, *padded_shape[1:])
            # FSDP padding is confined to the tail of the first dimension.
            payloads[name] = payload[:full_shape[0]].view(full_shape)
        payloads = self._gathered_payloads(payloads, out)
        if out is None:
            # Concrete format constructors accept quantizer/payloads and infer their device.
            # pylint: disable-next=unexpected-keyword-arg,missing-kwoa
            out = type(self)(logical_shape, self.dtype, quantizer=self.quantizer, **payloads)
        else:
            for name, value in payloads.items():
                setattr(out, name, value)
        out._fsdp_gather_buffers = buffers  # pylint: disable=protected-access
        # All physical payloads now own storage independent of the packed transport.
        gathered.untyped_storage().resize_(0)
        return out

    def fsdp_free_unsharded(self) -> None:
        """Release reconstructed payload storage while retaining reusable buffers."""
        for buffer in self._fsdp_gather_buffers:
            buffer.untyped_storage().resize_(0)
        self.update_usage(rowwise=False, colwise=False)

    @staticmethod
    def __new__(
        cls,
        shape: Iterable[int],
        dtype: torch.dtype,
        *,
        device: torch.device,
        requires_grad: bool = False,
    ) -> "QuantizedTensor":
        """Create a wrapper subclass without high-precision physical storage."""

        logical_shape = tuple(shape)
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            logical_shape,
            strides=_contiguous_strides(logical_shape),
            storage_offset=0,
            dtype=dtype,
            layout=torch.strided,
            device=device,
            requires_grad=requires_grad,
        )
        tensor._fsdp_gather_buffers = []
        return tensor

    def _new_with_transformed_data(
        self,
        transform: Callable[[torch.Tensor], torch.Tensor],
        *,
        requires_grad: bool,
    ) -> "QuantizedTensor":
        """Rebuild the wrapper after transforming its physical tensors."""

        raise NotImplementedError(
            f"{type(self).__name__} does not implement storage transformation."
        )

    @classmethod
    def __torch_dispatch__(
        cls,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Handle operations with a safe physical-storage interpretation."""

        del types
        kwargs = kwargs or {}
        tensor = args[0]
        if func == torch.ops.aten.copy_.default:
            source = args[1].to(device=tensor.device, dtype=torch.bfloat16)
            tensor.quantizer.quantize_and_update(tensor, source)
            return tensor
        if func == torch.ops.aten.detach.default:
            detached = tensor._new_with_transformed_data(  # pylint: disable=protected-access
                lambda value: value.detach(),
                requires_grad=False,
            )
            # nn.Parameter detaches the wrapper; its payload storage remains shared.
            detached._fsdp_gather_buffers = tensor._fsdp_gather_buffers  # pylint: disable=protected-access
            return detached
        if func == torch.ops.aten.clone.default:
            memory_format = kwargs.get("memory_format", torch.preserve_format)
            return tensor._new_with_transformed_data(  # pylint: disable=protected-access
                lambda value: value.clone(memory_format=memory_format),
                requires_grad=tensor.requires_grad,
            )
        if func == torch.ops.aten._to_copy.default:  # pylint: disable=protected-access
            requested_dtype = kwargs.get("dtype")
            if requested_dtype is not None and requested_dtype != tensor.dtype:
                raise ValueError(
                    "QuantizedTensor.to(dtype=...) requires explicit "
                    f"dequantization; logical dtype is {tensor.dtype}, "
                    f"requested {requested_dtype}."
                )
            device = kwargs.get("device", tensor.device)
            non_blocking = kwargs.get("non_blocking", False)
            return tensor._new_with_transformed_data(  # pylint: disable=protected-access
                lambda value: value.to(
                    device=device,
                    non_blocking=non_blocking,
                ),
                requires_grad=tensor.requires_grad,
            )
        raise NotImplementedError(
            f"{type(tensor).__name__} does not implement the operation {func}."
        )
