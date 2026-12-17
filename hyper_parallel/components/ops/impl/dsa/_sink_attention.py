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
"""DSA sparse-attention rescaling for parameter-sink attention."""

from typing import Any, Tuple

import torch
import torch.nn.functional as F
import torch_npu
from einops import rearrange
import omni_training_custom_ops  # noqa: F401  # pylint: disable=unused-import

from ._utils import packed_segments, selected_packed_keys, selected_packed_scores


def _sparse_attention_forward(
    query_nope, compressed_kv, query_rope, key_rope, topk_indices,
    batch_size, sequence_length, scale, actual_seq_qlen, actual_seq_kvlen,
):
    """Run sparse attention and restore the padded output's BSND layout."""
    query_nope, compressed_kv, query_rope, key_rope = [
        rearrange(tensor, "b s n d -> (b s) n d")
        for tensor in (query_nope, compressed_kv, query_rope, key_rope)
    ]
    output, softmax_max, softmax_sum = torch.ops.custom.npu_sparse_flash_attention_enhance(
        query_nope, compressed_kv, compressed_kv, topk_indices, scale,
        block_table=None,
        actual_seq_lengths_query=actual_seq_qlen,
        actual_seq_lengths_kv=actual_seq_kvlen,
        query_rope=query_rope,
        key_rope=key_rope,
        sparse_block_size=1,
        layout_query="TND",
        layout_kv="TND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=True,
    )
    if query_rope.size(-1) > 0:
        output = F.pad(output, [0, query_rope.size(-1)])
    output = rearrange(output, "(b s) n d -> b s n d", b=batch_size, s=sequence_length)
    return output, softmax_max, softmax_sum


def _sink_attention_forward(query_nope, query_rope, sink_key, sink_value, num_heads, scale, keep_prob):
    """Run the sink branch in SBH layout."""
    query = torch.cat([query_nope, query_rope], dim=-1)
    return torch_npu.npu_fusion_attention(
        rearrange(query, "b s n d -> s b (n d)"),
        rearrange(sink_key, "b s n d -> s b (n d)"),
        rearrange(sink_value, "b s n d -> s b (n d)"),
        num_heads, "SBH",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        scale=scale,
        keep_prob=keep_prob,
        inner_precise=0,
        sparse_mode=0,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
    )[:3]


def _rescale_sparse_outputs(
    output, softmax_max, softmax_sum, sink_output, sink_softmax_max, sink_softmax_sum,
    batch_size, sequence_length, num_heads,
):
    """Combine the two attention outputs using stable softmax weights."""
    sink_output = rearrange(sink_output, "s b (n d) -> b s n d", n=num_heads)
    softmax_max = softmax_max.transpose(0, 1).reshape(batch_size, sequence_length, num_heads)
    softmax_sum = softmax_sum.transpose(0, 1).reshape(batch_size, sequence_length, num_heads)
    sink_softmax_max = sink_softmax_max[:, :, :, 0].transpose(1, 2)
    sink_softmax_sum = sink_softmax_sum[:, :, :, 0].transpose(1, 2)
    combined_max = torch.maximum(softmax_max, sink_softmax_max)
    output_sum = softmax_sum * torch.exp(softmax_max - combined_max)
    sink_sum = sink_softmax_sum * torch.exp(sink_softmax_max - combined_max)
    combined_sum = output_sum + sink_sum
    output_scale = (output_sum / combined_sum).unsqueeze(-1)
    sink_scale = (sink_sum / combined_sum).unsqueeze(-1)
    return (output * output_scale + sink_output * sink_scale).to(dtype=output.dtype), output_scale, sink_scale


def _sparse_attention_backward(ctx, grad_rescaled_output, saved_tensors):
    """Compute sparse gradients and restore their BSND layout."""
    (
        query_nope, compressed_kv, query_rope, key_rope, sink_key, _, topk_indices,
        softmax_max, softmax_sum, _, _, output_scale, _, output, _,
    ) = saved_tensors
    query_nope, compressed_kv, query_rope, key_rope = [
        rearrange(tensor, "b s n d -> (b s) n d")
        for tensor in (query_nope, compressed_kv, query_rope, key_rope)
    ]
    grad_output = rearrange(output_scale * grad_rescaled_output, "b s n d -> (b s) n d")
    output = rearrange(output, "b s n d -> (b s) n d")
    if query_rope.size(-1) > 0:
        grad_output = grad_output[:, :, :-query_rope.size(-1)]
        output = output[:, :, :-query_rope.size(-1)]
    gradients = torch.ops.custom.npu_sparse_flash_attention_grad_enhance(
        query_nope, compressed_kv, compressed_kv, topk_indices,
        grad_output.to(sink_key.dtype), output, softmax_max, softmax_sum, ctx.scale,
        sparse_block_size=1,
        actual_seq_qlen=ctx.actual_seq_qlen,
        actual_seq_kvlen=ctx.actual_seq_kvlen,
        query_rope=query_rope,
        key_rope=key_rope,
        layout="TND",
        sparse_mode=3,
        attention_mode=2,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    return tuple(
        rearrange(tensor, "(b s) n d -> b s n d", b=ctx.batch_size, s=ctx.sequence_length)
        for tensor in gradients
    )


def _sink_attention_backward(ctx, grad_rescaled_output, saved_tensors):
    """Compute sink gradients and restore their BSND layout."""
    (
        query_nope, _, query_rope, _, sink_key, sink_value, _, _, _,
        sink_softmax_max, sink_softmax_sum, _, sink_scale, _, sink_output,
    ) = saved_tensors
    query = rearrange(torch.cat([query_nope, query_rope], dim=-1), "b s n d -> s b (n d)")
    grad_output = rearrange(sink_scale * grad_rescaled_output, "b s n d -> s b (n d)")
    grad_query, grad_key, grad_value = torch_npu.npu_fusion_attention_grad(
        query,
        rearrange(sink_key, "b s n d -> s b (n d)"),
        rearrange(sink_value, "b s n d -> s b (n d)"),
        grad_output.to(sink_key.dtype), ctx.num_heads, "SBH",
        pse=None,
        padding_mask=None,
        atten_mask=None,
        softmax_max=sink_softmax_max,
        softmax_sum=sink_softmax_sum,
        attention_in=rearrange(sink_output, "b s n d -> s b (n d)"),
        scale_value=ctx.scale,
        inner_precise=0,
        keep_prob=ctx.keep_prob,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
        sparse_mode=0,
    )[:3]
    return (
        rearrange(grad_query, "s b (n d) -> b s n d", n=ctx.num_heads),
        rearrange(grad_key, "s b (n d) -> b s n d", n=sink_key.size(2)),
        rearrange(grad_value, "s b (n d) -> b s n d", n=sink_value.size(2)),
    )


def _value_residual(grad_output, scale, dtype):
    """Recover the part of the scaled value VJP lost at the branch kernel input."""
    scaled = grad_output.float() * scale
    return scaled - scaled.to(dtype).float()


def _normalizer_backward(ctx, grad_output, saved_tensors):
    """Differentiate the merge weights and accumulate branch rounding residuals in FP32."""
    query, key, q_rope, k_rope, sink_key, _, indices, maximum, total = saved_tensors[:9]
    alpha, beta, sparse_output, sink_output = saved_tensors[11:]
    mass_gradient = (
        (grad_output.float() * (sparse_output.float() - sink_output.float())).sum(-1)
        * alpha.squeeze(-1) * beta.squeeze(-1)
    )
    query, key, q_rope, k_rope = (tensor.flatten(0, 1).float() for tensor in (query, key, q_rope, k_rope))
    grad_query, grad_key, grad_q_rope, grad_k_rope = (
        torch.zeros_like(tensor) for tensor in (query, key, q_rope, k_rope)
    )
    mass_gradient = mass_gradient.flatten(0, 1)
    sparse_residual = _value_residual(grad_output[..., :key.shape[-1]], alpha, sink_key.dtype).flatten(0, 1)
    for qs, qe, ks, ke in packed_segments(ctx.actual_seq_qlen, ctx.actual_seq_kvlen):
        for start in range(qs, qe, 32):
            end = min(start + 32, qe)
            selected_indices = indices[start:end]
            causal_end = torch.arange(start, end, device=query.device) - qe + ke - ks
            selected, valid = selected_packed_keys(key[ks:ke], selected_indices, causal_end=causal_end)
            rotary, _ = selected_packed_keys(k_rope[ks:ke], selected_indices, causal_end=causal_end)
            scores = (selected_packed_scores(query[start:end], selected)
                      + selected_packed_scores(q_rope[start:end], rotary)) * ctx.scale
            probabilities = (
                scores.masked_fill(~valid.unsqueeze(2), -torch.inf) - maximum[:, start:end].transpose(0, 1)[..., None]
            ).exp() / total[:, start:end].transpose(0, 1)[..., None].clamp_min(torch.finfo(torch.float32).tiny)
            weights = probabilities * mass_gradient[start:end].unflatten(-1, scores.shape[1:3])[..., None] * ctx.scale
            for source, selected_keys, query_grad, key_grad in (
                (query, selected, grad_query, grad_key), (q_rope, rotary, grad_q_rope, grad_k_rope),
            ):
                query_grad[start:end] = torch.einsum("tngk,tnkd->tngd", weights, selected_keys).flatten(1, 2)
                rows = torch.einsum("tngk,tngd->tnkd", weights, source[start:end].unflatten(1, scores.shape[1:3]))
                # The compressed bank is both K and V. Reuse the gathered
                # probabilities and scatter both contributions together.
                if key_grad is grad_key:
                    residual = sparse_residual[start:end].unflatten(1, scores.shape[1:3])
                    rows.add_(torch.einsum("tngk,tngd->tnkd", probabilities, residual))
                positions = selected_indices.clamp(0, ke - ks - 1).long() + ks
                heads = torch.arange(key.shape[1], device=key.device)[None, :, None].expand_as(positions)
                key_grad.index_put_((positions.flatten(), heads.flatten()), rows.flatten(0, 2), accumulate=True)

    full_query = torch.cat((query, q_rope), dim=-1).reshape(*saved_tensors[0].shape[:-1], -1)
    sink_probabilities = (torch.einsum("bthd,bshd->bths", full_query, sink_key.float()) * ctx.scale).softmax(-1)
    sink_weights = -mass_gradient.reshape_as(saved_tensors[0][..., 0])[..., None] * sink_probabilities * ctx.scale
    sink_query_gradient = torch.einsum("bths,bshd->bthd", sink_weights, sink_key.float()).flatten(0, 1)
    sink_key_gradient = torch.einsum("bths,bthd->bshd", sink_weights, full_query)
    # With dropout only the kernel has the sampled mask.
    sink_value_residual = 0.0
    if ctx.keep_prob == 1.0:
        residual = _value_residual(grad_output, beta, sink_key.dtype)
        sink_value_residual = torch.einsum("bths,bthd->bshd", sink_probabilities, residual)
    sink_q, sink_q_rope = sink_query_gradient.split((query.shape[-1], q_rope.shape[-1]), dim=-1)
    return (
        (grad_query + sink_q).reshape_as(saved_tensors[0]),
        grad_key.reshape_as(saved_tensors[1]),
        (grad_q_rope + sink_q_rope).reshape_as(saved_tensors[2]),
        grad_k_rope.reshape_as(saved_tensors[3]),
        sink_key_gradient,
        sink_value_residual,
    )


class _SparseAttentionRescale(torch.autograd.Function):
    """Autograd bridge for sparse attention with separate sink parameters."""

    @staticmethod
    def forward(
        ctx: Any,
        query_nope: torch.Tensor,
        compressed_kv: torch.Tensor,
        query_rope: torch.Tensor,
        key_rope: torch.Tensor,
        sink_key: torch.Tensor,
        sink_value: torch.Tensor,
        topk_indices: torch.Tensor,
        batch_size: int,
        sequence_length: int,
        num_heads: int,
        scale: float,
        keep_prob: float,
        actual_seq_qlen: torch.Tensor,
        actual_seq_kvlen: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run sparse and sink attention and rescale their outputs."""
        output, softmax_max, softmax_sum = _sparse_attention_forward(
            query_nope, compressed_kv, query_rope, key_rope, topk_indices,
            batch_size, sequence_length, scale, actual_seq_qlen, actual_seq_kvlen,
        )
        sink_output, sink_softmax_max, sink_softmax_sum = _sink_attention_forward(
            query_nope, query_rope, sink_key, sink_value, num_heads, scale, keep_prob,
        )
        rescaled_output, output_scale, sink_scale = _rescale_sparse_outputs(
            output, softmax_max, softmax_sum, sink_output, sink_softmax_max, sink_softmax_sum,
            batch_size, sequence_length, num_heads,
        )

        ctx.save_for_backward(
            query_nope,
            compressed_kv,
            query_rope,
            key_rope,
            sink_key,
            sink_value,
            topk_indices,
            softmax_max,
            softmax_sum,
            sink_softmax_max,
            sink_softmax_sum,
            output_scale,
            sink_scale,
            output,
            rearrange(sink_output, "s b (n d) -> b s n d", n=num_heads),
        )
        ctx.batch_size = batch_size
        ctx.sequence_length = sequence_length
        ctx.num_heads = num_heads
        ctx.scale = scale
        ctx.keep_prob = keep_prob
        ctx.actual_seq_qlen = actual_seq_qlen
        ctx.actual_seq_kvlen = actual_seq_kvlen
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        return rescaled_output, softmax_max, softmax_sum

    @staticmethod
    def backward(
        ctx: Any,
        grad_rescaled_output: torch.Tensor,
        grad_softmax_max: torch.Tensor,
        grad_softmax_sum: torch.Tensor,
    ) -> tuple:
        """Run the explicit sparse- and fusion-attention backward operators.

        Args:
            ctx: Autograd context containing the saved forward tensors.
            grad_rescaled_output: Gradient of the rescaled attention output.
            grad_softmax_max: Unused gradient of the sparse softmax maximum.
            grad_softmax_sum: Unused gradient of the sparse softmax sum.
        """
        del grad_softmax_max, grad_softmax_sum
        saved_tensors = ctx.saved_tensors
        grad_query_nope, grad_key, grad_value, grad_query_rope, grad_key_rope = _sparse_attention_backward(
            ctx, grad_rescaled_output, saved_tensors,
        )
        sink_grad_query, sink_grad_key, sink_grad_value = _sink_attention_backward(
            ctx, grad_rescaled_output, saved_tensors,
        )
        sink_grad_query_nope, sink_grad_query_rope = torch.split(
            sink_grad_query,
            [saved_tensors[0].size(-1), saved_tensors[2].size(-1)],
            dim=-1,
        )
        # Branch kernels differentiate their own normalized outputs. The merge
        # weights also depend on Q/K, including the sink's rotary value tail.
        corrections = _normalizer_backward(ctx, grad_rescaled_output, saved_tensors)
        return (
            (grad_query_nope.float() + sink_grad_query_nope.float() + corrections[0]).to(saved_tensors[0].dtype),
            (grad_key.float() + grad_value.float() + corrections[1]).to(saved_tensors[1].dtype),
            (grad_query_rope.float() + sink_grad_query_rope.float() + corrections[2]).to(saved_tensors[2].dtype),
            (grad_key_rope.float() + corrections[3]).to(saved_tensors[3].dtype),
            (sink_grad_key.float() + corrections[4]).to(saved_tensors[4].dtype),
            (sink_grad_value.float() + corrections[5]).to(saved_tensors[5].dtype),
            *((None,) * 8),
        )


def dsa_sparse_attention_rescale(
    query_nope: torch.Tensor,
    compressed_kv: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sink_key: torch.Tensor,
    sink_value: torch.Tensor,
    topk_indices: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    num_heads: int,
    scale: float,
    keep_prob: float,
    actual_seq_qlen: torch.Tensor,
    actual_seq_kvlen: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine DSA sparse attention and parameter-sink attention.

    The four DSA states and both sink states use BSND layout. ``topk_indices``
    is the int32 output from :func:`dsa_indexer`; sequence lengths are
    cumulative int32 NPU tensors. The returned BSND output is followed by the
    sparse-attention softmax maximum and sum used by :func:`dsa_kl_loss`.
    """
    return _SparseAttentionRescale.apply(
        query_nope,
        compressed_kv,
        query_rope,
        key_rope,
        sink_key,
        sink_value,
        topk_indices,
        batch_size,
        sequence_length,
        num_heads,
        scale,
        keep_prob,
        actual_seq_qlen,
        actual_seq_kvlen,
    )
