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

"""Unit tests for the Muon optimizer."""

from contextlib import nullcontext
from typing import Tuple, Union
from unittest import TestCase
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.components.functional import make_gram_newton_schulz
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard, StridedShard
from hyper_parallel.core.optimizer import muon_shard
from hyper_parallel.core.optimizer.muon import (
    Muon,
    NSInputTransform,
    _NS_ASYM5_COEFFS,
    _NS_LEGACY_COEFFS,
    _gram_ns_segment,
    zeropower_via_newtonschulz5,
)
from hyper_parallel.core.optimizer.muon_shard import (
    build_pad_ns_inputs,
    build_param_shard_metadata_for_group,
    chunk_update_by_layout,
    fused_allgather_dtensor_params,
)
from hyper_parallel.core.optimizer.optimizer import BaseDistributedOptimizer
from hyper_parallel.core.optimizer.sharding_category import (
    CommDomainKey,
    HSDPCommGroup,
    HSDPGroupAssignment,
    ParamLayoutSpec,
    ParamRecord,
)
from hyper_parallel.tools.dryrun.patches.trainer.optimizer import install_optimizer_patches


def _plain_ns_group(**overrides):
    """Group dict covering every key consumed by the batched NS paths."""
    group = {
        "lr": 0.01,
        "matched_adamw_rms": 0.2,
        "ns_steps": 1,
        "ns_variant": "asym5",
        "ns_coefficients": None,
        "ns_epsilon": 1e-10,
        "zero_rms_scale_mode": "zero",
        "apply_lr_in_update": False,
    }
    group.update(overrides)
    return group


def test_build_shard_metadata_updates_existing_record():
    """Refresh shard metadata without invalidating a batch's parameter record."""
    parameter = torch.nn.Parameter(torch.ones(3, 4))
    record = ParamRecord(0, parameter)
    domain = CommDomainKey((1,), (0,), (), (0,))
    layout = ParamLayoutSpec(2, ((0, 0),), ())
    records = [record]
    group = HSDPCommGroup(domain, layout, shard_pgs=(None,), records=records)

    first_meta = build_param_shard_metadata_for_group(group)[parameter]
    latest_meta = build_param_shard_metadata_for_group(group)[parameter]

    assert group.records is records
    assert group.records[0] is record
    assert record.shard_meta is latest_meta
    assert first_meta is not latest_meta
    assert latest_meta.stage_metas[0].split_sizes == (3,)


def test_compute_batched_ns_updates_accepts_plain_parameter_without_sharding():
    """The no-shard path should support ordinary torch parameters."""
    optimizer = object.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    optimizer.zeropower_fn = None
    optimizer.ns_algorithm = "standard"
    optimizer.gram_newton_schulz_reset_iterations = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


def test_compute_batched_ns_updates_with_transform_accepts_plain_parameter():
    """The ns_transform_fn routing path should also support plain parameters."""
    optimizer = object.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = lambda param_fqn, ns_input: None
    optimizer.zeropower_fn = None
    optimizer.ns_algorithm = "standard"
    optimizer.gram_newton_schulz_reset_iterations = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


@pytest.mark.parametrize("input_mode", ["plain", "reshape", "transform"])
def test_muon_gram_callback_restores_updates(input_mode: str) -> None:
    """Feature: Gram NS callback integration.

    Description: Run plain, reshape and reversible transform preparation routes.
    Expectation: The two-argument callback restores updates to the original shape.
    """
    calls = []

    def backend(inputs: torch.Tensor) -> torch.Tensor:
        """Record the prepared shape and return deterministic updates."""
        calls.append(tuple(inputs.shape))
        return inputs.clone().mul_(2)

    implementation = MagicMock(return_value=backend)
    with patch(
        "hyper_parallel.components.functional.gram_newton_schulz._load_gram_newton_schulz",
        return_value=implementation,
    ):
        callback = make_gram_newton_schulz([(1, 0, 0)] * 3, use_kernels=False)

    optimizer = object.__new__(Muon)
    optimizer.zeropower_fn = callback
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    parameter = torch.nn.Parameter(torch.ones(8, 8))
    parameter.model_name = "weight"
    original = torch.arange(64, dtype=torch.float32).view(8, 8)

    if input_mode == "reshape":
        optimizer.reshape_fn = lambda name, tensor: [tensor.view(4, 2, 8)]
    elif input_mode == "transform":
        def transform(name: str, tensor: torch.Tensor) -> NSInputTransform:
            """Split a matrix into slices with a matching restoration callback."""
            assert name == parameter.model_name, f"expected={parameter.model_name}, got={name}"
            def restore(updates: list[torch.Tensor], output: torch.Tensor) -> None:
                """Join transformed slice updates in their original order."""
                output.copy_(torch.cat(updates, dim=0))

            return NSInputTransform(tensors=[tensor[:4], tensor[4:]], restore=restore)

        optimizer.ns_transform_fn = transform

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], {parameter: original.clone()},
        _plain_ns_group(ns_steps=3, matched_adamw_rms=0, zero_rms_scale_mode="use_lr"), no_shard=True,
    )
    torch.testing.assert_close(updates[parameter], original * 2)
    expected_shapes = {"plain": (8, 8), "reshape": (4, 2, 8), "transform": (2, 4, 8)}
    assert calls == [expected_shapes[input_mode]], f"expected={expected_shapes[input_mode]}, got={calls}"
    assert len(implementation.call_args.kwargs["ns_coefficients"]) == 3, (
        f"expected=3 coefficient groups, got={implementation.call_args.kwargs['ns_coefficients']}"
    )


@pytest.mark.parametrize("variant,steps", [("legacy", 1), ("legacy", 6), ("asym5", 1), ("asym5", 5), ("asym5", 6)])
def test_native_ns_coefficient_resolution_preserves_updates(variant: str, steps: int) -> None:
    """Feature: Native NS coefficient resolution.

    Description: Compare legacy/asym5 schedules against explicit custom schedules.
    Expectation: Updates remain bitwise equal, including asym5 step truncation.
    """
    coefficients = (_NS_LEGACY_COEFFS,) * steps if variant == "legacy" else _NS_ASYM5_COEFFS[:steps]
    inputs = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(17))
    expected = zeropower_via_newtonschulz5(
        inputs, steps=len(coefficients), ns_variant="custom", ns_coefficients=coefficients,
    )
    actual = zeropower_via_newtonschulz5(inputs, steps=steps, ns_variant=variant)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestNativeGramNewtonSchulz(TestCase):
    """Validate the native Gram recurrence and its standard-path boundaries."""

    def test_normalization_precision_and_rectangular_batches(self) -> None:
        """Feature: Gram arithmetic for high-precision inputs.

        Description: Run rectangular batches with FP32 and FP64 inputs.
        Expectation: Computation matches in FP16 and the output restores the input dtype.
        """
        generator = torch.Generator().manual_seed(17)
        inputs = torch.randn(2, 3, 8, 24, dtype=torch.float64, generator=generator).transpose(0, 1)
        coefficients = [(1.5, -0.5, 0.125)] * 4
        for variant, steps, schedule in (
            ("asym5", 2, None), ("asym5", 6, None), ("legacy", 9, None), ("custom", 4, coefficients),
        ):
            for value in (inputs, inputs.mT):
                with self.subTest(variant=variant, steps=steps, shape=value.shape):
                    original = value.clone()
                    expected = zeropower_via_newtonschulz5(
                        value.float(), steps, variant, ns_coefficients=schedule, ns_algorithm="gram",
                    ).double()
                    actual = zeropower_via_newtonschulz5(
                        value, steps, variant, ns_coefficients=schedule, ns_algorithm="gram",
                    )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(value, original, rtol=0, atol=0)

    def test_low_precision_and_degenerate_inputs(self) -> None:
        """Feature: Gram arithmetic for low-rank inputs.

        Description: Orthogonalize zero and rank-one BF16 and FP16 inputs.
        Expectation: Zero stays zero and rank-one updates stay close to the FP64 reference.
        """
        generator = torch.Generator().manual_seed(31)
        rank_one = torch.randn(8, 1, generator=generator) @ torch.randn(1, 24, generator=generator)
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                zeros = torch.zeros(8, 24, dtype=dtype)
                torch.testing.assert_close(
                    zeropower_via_newtonschulz5(zeros, 5, ns_algorithm="gram"), zeros, rtol=0, atol=0,
                )
                inputs = rank_one.to(dtype)
                expected = zeropower_via_newtonschulz5(inputs.double(), 5)
                actual = zeropower_via_newtonschulz5(inputs, 5, ns_algorithm="gram")
                standard = zeropower_via_newtonschulz5(inputs, 5)
                self.assertEqual(actual.dtype, dtype)
                gram_error = (actual - expected).norm() / expected.norm()
                standard_error = (standard - expected).norm() / expected.norm()
                self.assertLess(gram_error.item(), min(0.12, standard_error.item()))

    def test_near_square_and_single_step_use_gram(self) -> None:
        """Feature: Gram selection for rectangular matrices.

        Description: Run near-square inputs and a one-step schedule.
        Expectation: The Gram segment receives the matrix in its original orientation.
        """
        generator = torch.Generator().manual_seed(19)
        for shape, steps in (((8, 9), 5), ((9, 8), 5), ((8, 24), 1)):
            with self.subTest(shape=shape, steps=steps):
                inputs = torch.randn(shape, generator=generator).bfloat16()
                with patch("hyper_parallel.core.optimizer.muon._gram_ns_segment", wraps=_gram_ns_segment) as segment:
                    actual = zeropower_via_newtonschulz5(inputs, steps, ns_algorithm="gram")
                self.assertEqual(segment.call_args_list[0].args[0].shape, (1, *shape))
                self.assertEqual(actual.shape, inputs.shape)

    def test_square_uses_upstream_standard_fp16_step(self) -> None:
        """Feature: Square matrix fallback in Gram mode.

        Description: Run one step on a square BF16 input.
        Expectation: The result matches the upstream FP16 standard recurrence.
        """
        inputs = torch.randn(8, 8, generator=torch.Generator().manual_seed(19)).bfloat16()
        coeff_a, coeff_b, coeff_c = _NS_ASYM5_COEFFS[0]
        normalized = (inputs.float() / (inputs.float().norm() + 1e-10)).half()
        gram = normalized @ normalized.mT
        polynomial = torch.addmm(gram, gram, gram, beta=coeff_b, alpha=coeff_c)
        expected = torch.addmm(normalized, polynomial, normalized, beta=coeff_a).bfloat16()
        actual = zeropower_via_newtonschulz5(inputs, 1, ns_algorithm="gram")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_restarts_follow_config_and_effective_steps(self) -> None:
        """Feature: Configurable Gram restarts.

        Description: Exercise default, disabled, and explicit restart positions.
        Expectation: Each segment ends at a configured restart or the final iteration.
        """
        inputs = torch.randn(4, 8, generator=torch.Generator().manual_seed(20))
        for variant, restarts, expected_lengths in (
            ("legacy", None, [2, 7]),
            ("legacy", [], [9]),
            ("legacy", [4, 1, 4, 9, 10], [1, 3, 5]),
            ("asym5", [2, 4, 5, 6], [2, 2, 1]),
        ):
            with self.subTest(variant=variant, restarts=restarts):
                with patch("hyper_parallel.core.optimizer.muon._gram_ns_segment", wraps=_gram_ns_segment) as segment:
                    zeropower_via_newtonschulz5(
                        inputs, 9, variant, ns_algorithm="gram",
                        gram_newton_schulz_reset_iterations=restarts,
                    )
                self.assertEqual([len(call_args.args[2]) for call_args in segment.call_args_list], expected_lengths)

    def test_zero_steps_and_empty_inputs_preserve_contract(self) -> None:
        """Feature: Gram input edge cases.

        Description: Run zero steps and inputs with empty dimensions.
        Expectation: Outputs match the existing normalization and empty input behavior.
        """
        for inputs, steps in ((torch.ones(4, 8), 0), (torch.empty(0, 4, 8), 5), (torch.empty(0, 8), 5)):
            with self.subTest(shape=inputs.shape, steps=steps):
                expected = zeropower_via_newtonschulz5(inputs, steps)
                actual = zeropower_via_newtonschulz5(inputs, steps, ns_algorithm="gram")
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_invalid_algorithm(self) -> None:
        """Feature: Newton-Schulz algorithm selection.

        Description: Pass an unsupported algorithm name.
        Expectation: The entry point raises ValueError.
        """
        with self.assertRaisesRegex(ValueError, "ns_algorithm"):
            zeropower_via_newtonschulz5(torch.ones(4, 8), 5, ns_algorithm="unknown")


def test_muon_rejects_invalid_ns_variant():
    """ns_variant outside legacy/asym5/custom must raise."""
    with pytest.raises(ValueError, match="ns_variant"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="unknown")


def test_muon_rejects_ns_coefficients_without_custom_variant():
    """ns_coefficients is only valid together with ns_variant='custom'."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="asym5",
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_missing_or_short_ns_coefficients():
    """Custom NS requires at least ns_steps coefficient groups."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="custom")
    with pytest.raises(ValueError, match="exceeds"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=2,
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_malformed_ns_coefficients():
    """Each custom coefficient group must hold three finite values."""
    with pytest.raises(ValueError, match="exactly three"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, -4.7750)],
        )
    with pytest.raises(ValueError, match="finite"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, float("inf"), 2.0315)],
        )


def test_muon_rejects_invalid_ns_epsilon_and_zero_rms_scale_mode():
    """ns_epsilon must be finite non-negative; zero_rms_scale_mode must be known."""
    with pytest.raises(ValueError, match="ns_epsilon"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_epsilon=-1e-10)
    with pytest.raises(ValueError, match="zero_rms_scale_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], zero_rms_scale_mode="keep")


def test_async_hierarchical_broadcast_waits_between_mesh_dimensions():
    """A relay dimension must wait before forwarding the shared buffer."""
    first_work = MagicMock()
    final_work = MagicMock()
    process_groups = (MagicMock(), MagicMock())

    with patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_global_rank",
            side_effect=[0, 1],
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.broadcast",
            side_effect=[first_work, final_work],
    ) as broadcast:
        handles = BaseDistributedOptimizer._hierarchical_broadcast_buffer_async(  # pylint: disable=protected-access
            torch.ones(4),
            src_coord=(0, 0),
            replicate_pgs=process_groups,
            local_coord=(0, 0),
        )

    assert broadcast.call_count == 2
    first_work.wait.assert_called_once_with()
    final_work.wait.assert_not_called()
    assert handles == [final_work]


def test_muon_overlap_spreads_local_batches_by_default() -> None:
    """Split five local batches across one shard batch's gather and broadcast windows."""
    local_params = [torch.nn.Parameter(torch.ones(2, cols)) for cols in range(2, 7)]
    for param in local_params:
        param.grad = torch.ones_like(param)
    shard_param = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([shard_param, *local_params], overlap_shard_comm=True)
    shard_group = MagicMock()
    assignment = MagicMock(owned_params=[shard_param], shard_pgs=(shard_group,), is_shard=True,
                           is_replicated=False)
    optimizer._hsdp_assignment_batches = {  # pylint: disable=protected-access
        0: {"batch_groups": [{"sub_batches": [assignment]}], "no_comm": local_params},
    }
    calls = MagicMock()

    def run_shard_collectives(*_args, overlap_work, **_kwargs):
        """Run the callback once during gather and once during broadcast."""
        calls.gather()
        overlap_work()
        calls.broadcast()
        overlap_work()
        calls.apply()

    with patch("hyper_parallel.core.optimizer.muon.dist.get_world_size", return_value=2), \
            patch.object(optimizer, "_shard_pipeline_key", return_value=(torch.device("cpu"), (shard_group,), ())), \
            patch.object(optimizer, "_process_shard_params", side_effect=run_shard_collectives), \
            patch.object(optimizer, "_process_unshard_params", side_effect=lambda *_: calls.local()):
        optimizer.step()

    expected = [call.gather(), call.local(), call.local(), call.broadcast(),
                call.local(), call.local(), call.local(), call.apply()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("local_error", [False, True])
def test_muon_async_gather_waits_after_local_work(local_error: bool) -> None:
    """Feature: Run independent Muon work during an asynchronous gather.

    Description: Mock a gather whose output only becomes readable when its work is waited on.
    Expectation: Local work runs before the wait, including when local work raises.
    """
    calls = MagicMock()
    if local_error:
        calls.local_work.side_effect = RuntimeError("local work failed")
    group = MagicMock()
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    local = torch.arange(1, 3, dtype=torch.bfloat16).view(1, 2)

    def gather(output, packed, *, group, async_op):
        """Expose gathered data only when the caller waits for the handle."""
        calls.launch(group, async_op)
        calls.wait.side_effect = lambda: output.copy_(packed.repeat(2))
        return calls

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        if local_error:
            with pytest.raises(RuntimeError, match="local work failed"):
                fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
        else:
            result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
            torch.testing.assert_close(result, local.repeat(2, 1), rtol=0, atol=0)

    expected = [call.launch(group, True), call.local_work(), call.wait()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("async_gather", [False, True])
def test_muon_gather_stages_cpu_offload_on_group_device(async_gather: bool) -> None:
    """Feature: Stage CPU-offloaded Muon gathers on the collective device.

    Description: Simulate a collective device distinct from the CPU tensor device.
    Expectation: The gather uses the collective device and returns the full input on CPU.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    group = MagicMock()
    work = MagicMock()
    callback = MagicMock() if async_gather else None
    comm_device = torch.device("meta")

    with FakeTensorMode(), patch.object(muon_shard, "_comm_device_for_group", return_value=comm_device), \
            patch.object(muon_shard, "dist") as dist:
        local = torch.empty((1, 2), dtype=torch.bfloat16, device="cpu")
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.return_value = work

        result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=callback)

    devices = tuple(tensor.device for tensor in dist.all_gather_into_tensor.call_args.args)
    assert devices == (comm_device, comm_device), f"Expected buffers on {comm_device}, got {devices}"
    assert result.device == local.device, f"Expected NS input on {local.device}, got {result.device}"
    assert result.shape == (2, 2), f"Expected gathered shape (2, 2), got {result.shape}"
    assert work.wait.call_count == int(async_gather), f"Expected {int(async_gather)} waits, got {work.wait.call_count}"


def test_muon_pad_ns_inputs_uses_fallback_only_without_real_inputs() -> None:
    """Feature: Match the communication dtype when a rank has no valid gradient.

    Description: Construct padding for float32 parameters with and without a real NS input.
    Expectation: An explicit fallback controls empty input batches; real inputs take precedence.
    """
    first = torch.nn.Parameter(torch.ones(2, 2))
    second = torch.nn.Parameter(torch.ones(2, 2))
    inputs = build_pad_ns_inputs([first], {}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[0], torch.zeros((2, 2), dtype=torch.bfloat16))

    reference = torch.ones((2, 2), dtype=torch.float64)
    inputs = build_pad_ns_inputs([first, second], {first: reference}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[1], torch.zeros_like(reference))


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_muon_serial_gather_matches_bf16_payload_without_gradients(param_dtype: torch.dtype) -> None:
    """Feature: Stable Muon communication payloads for ranks without gradients.

    Description: Pack serial shard gathers with and without a real BF16 NS input.
    Expectation: Both payloads have the same dtype and padding, independent of parameter dtype.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=param_dtype))
    optimizer = Muon([parameter])
    process_group = MagicMock()
    records = [ParamRecord(0, parameter)]
    assignment = HSDPGroupAssignment(
        owned_records=records,
        all_records=records,
        owner_by_index={0: ()},
        replicate_group_ranks=(),
        replicate_sizes=(),
        shard_pgs=(process_group,),
        layout_spec=ParamLayoutSpec(2, ((0, 0),), ()),
        is_shard=True,
    )
    payloads = []

    def gather(output: torch.Tensor, packed: torch.Tensor, *, group: object) -> None:
        """Record the real packed payload and simulate two identical shards."""
        assert group is process_group, f"Expected group {process_group}, got {group}"
        payloads.append(packed.clone())
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon.dist") as muon_dist, \
            patch.object(muon_shard, "dist") as shard_dist, \
            patch.object(optimizer, "_compute_shard_updates", return_value={}):
        muon_dist.get_world_size.return_value = shard_dist.get_world_size.return_value = 2
        muon_dist.get_rank.return_value = 0
        shard_dist.all_gather_into_tensor.side_effect = gather
        for ns_inputs in ({parameter: torch.ones(2, 2, dtype=torch.bfloat16)}, {}):
            optimizer._gather_and_compute_shard_updates(
                [parameter], ns_inputs, assignment, {0: (0,)}, optimizer.param_groups[0], {},
            )

    assert len(payloads) == 2, f"Expected two collective payloads, got {len(payloads)}"
    assert payloads[0].dtype == torch.bfloat16, f"Expected BF16 NS payload, got {payloads[0].dtype}"
    torch.testing.assert_close(payloads[1], torch.zeros_like(payloads[0]), rtol=0, atol=0)


def test_muon_gather_reuses_owner_slot_with_column_shards() -> None:
    """Feature: Reusable pipeline storage for owner NS inputs.

    Description: Gather column shards with padding and unpack only the owner's matrix into reusable storage.
    Expectation: Reused storage contains the next gather and never aliases the raw gather buffer.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 1),), replicate_mesh_dims=())
    group = MagicMock()
    local = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
    gather_buffers, owner_buffers = {}, {}

    def gather(output, packed, *, group):  # pylint: disable=unused-argument
        """Return a copy of the local shard for each rank."""
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        first, skipped = fused_allgather_dtensor_params(
            [local, local], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )
        torch.testing.assert_close(first, local.repeat(1, 2), rtol=0, atol=0)
        assert skipped is None, f"Unowned input should be empty, got {skipped}"
        second, = fused_allgather_dtensor_params(
            [local + 1], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )

    torch.testing.assert_close(second, (local + 1).repeat(1, 2), rtol=0, atol=0)
    assert first.data_ptr() == second.data_ptr(), f"Owner buffer was replaced: {first.data_ptr()}, {second.data_ptr()}"
    assert all(tmp.data_ptr() != second.data_ptr() for tmp in gather_buffers.values()), (
        f"Owner buffer {second.data_ptr()} aliases a raw gather buffer"
    )


@pytest.mark.parametrize("mode", ["legacy", "vanilla"])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("momentum", [0.0, 0.95, (0.7, 0.9)])
def test_muon_momentum_matches_multistep_scalar_reference(
        mode: str, nesterov: bool, momentum: Union[float, Tuple[float, float]],
) -> None:
    """Feature: Selectable Muon momentum formulas.

    Description: Compare both modes and Nesterov settings with multistep scalar recurrences.
    Expectation: BF16 updates and persistent momentum buffers match the reference.
    """
    parameter = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    optimizer = Muon([parameter], momentum=momentum, momentum_mode=mode, nesterov=nesterov)
    update_beta, buffer_beta = momentum if isinstance(momentum, tuple) else (momentum, momentum)
    reference_buffer = [0.0] * 4
    gradients = [[1.0, -2.0, 0.5, 3.0], [-0.5, 1.0, -4.0, 0.25], [2.0, 0.0, 1.0, -1.0]]

    for gradient in gradients:
        parameter.grad = torch.tensor(gradient, dtype=torch.float64).view(2, 2)
        expected_update = []
        next_buffer = []
        for grad, old_buffer in zip(gradient, reference_buffer):
            if mode == "legacy":
                candidate = grad + update_beta * old_buffer
                update = grad + update_beta * candidate if nesterov else candidate
                buffer = grad + buffer_beta * old_buffer
            else:
                candidate = (1 - update_beta) * grad + update_beta * old_buffer
                update = (1 - update_beta) * grad + update_beta * candidate if nesterov else candidate
                buffer = (1 - buffer_beta) * grad + buffer_beta * old_buffer
            expected_update.append(update)
            next_buffer.append(buffer)

        actual = optimizer._update_muon_momentum(  # pylint: disable=protected-access
            optimizer.param_groups[0], [parameter])
        expected = torch.tensor(expected_update, dtype=torch.float64).view(2, 2).to(torch.bfloat16)
        torch.testing.assert_close(actual[parameter], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[parameter]["momentum_buffer"],
            torch.tensor(next_buffer, dtype=torch.float64).view(2, 2), rtol=1e-14, atol=1e-14,
        )
        reference_buffer = next_buffer


@pytest.mark.parametrize("dtypes", [
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.bfloat16),
])
@pytest.mark.parametrize("mode", ["legacy", "vanilla"])
def test_muon_mixed_dtype_momentum_returns_per_tensor_bfloat16_inputs(
        dtypes: Tuple[torch.dtype, torch.dtype], mode: str,
) -> None:
    """Feature: Mixed-dtype Muon momentum preparation.

    Description: Compute one momentum update for BF16 and FP32 parameters in both orders.
    Expectation: Every Newton-Schulz input is BF16 regardless of parameter order.
    """
    parameters = [
        torch.nn.Parameter(torch.zeros(2, 2, dtype=dtype))
        for dtype in dtypes
    ]
    optimizer = Muon(parameters, momentum=0.95, nesterov=True, momentum_mode=mode)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)

    with patch.object(torch, "_foreach_add", wraps=torch._foreach_add) as foreach_add, \
            patch.object(torch, "_foreach_lerp", wraps=torch._foreach_lerp) as foreach_lerp:
        updates = optimizer._update_muon_momentum(  # pylint: disable=protected-access
            optimizer.param_groups[0], parameters,
        )

    actual_dtypes = tuple(updates[parameter].dtype for parameter in parameters)
    expected_dtypes = (torch.bfloat16, torch.bfloat16)
    assert actual_dtypes == expected_dtypes, (
        f"Muon NS input dtype mismatch: expected={expected_dtypes}, actual={actual_dtypes}, "
        f"parameter_dtypes={dtypes}"
    )
    foreach_calls = foreach_add.call_args_list + foreach_lerp.call_args_list
    actual_foreach_dtypes = [
        tuple(tensor.dtype for tensor in call.args[0])
        for call in foreach_calls
    ]
    expected_foreach_dtypes = [(dtypes[0],), (dtypes[1],)]
    assert actual_foreach_dtypes == expected_foreach_dtypes, (
        f"Muon foreach dtype regions mismatch: expected={expected_foreach_dtypes}, "
        f"actual={actual_foreach_dtypes}"
    )


def test_muon_default_step_matches_explicit_legacy() -> None:
    """Feature: Backward-compatible Muon momentum defaults.

    Description: Run the default and explicit legacy optimizers with identical gradients.
    Expectation: Parameter trajectories remain identical across multiple steps.
    """
    first = torch.nn.Parameter(torch.eye(2))
    second = torch.nn.Parameter(torch.eye(2))
    default = Muon([first])
    legacy = Muon([second], momentum_mode="legacy")

    for step in range(3):
        gradient = torch.tensor([[1.0 + step, -0.5], [0.25, 2.0 - step]])
        first.grad = gradient.clone()
        second.grad = gradient.clone()
        default.step()
        legacy.step()
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["unknown", None, 1])
def test_muon_rejects_invalid_momentum_mode(mode: object) -> None:
    """Feature: Muon momentum configuration validation.

    Description: Construct Muon with unsupported momentum mode values.
    Expectation: Invalid modes raise a descriptive ValueError.
    """
    with pytest.raises(ValueError, match="momentum_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], momentum_mode=mode)


def test_muon_rejects_invalid_stored_momentum_mode() -> None:
    """Feature: Muon momentum runtime validation.

    Description: Attempt a step after the stored momentum mode has become invalid.
    Expectation: The optimizer rejects the invalid mode instead of updating the parameter.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter])
    optimizer._update_muon_momentum_mode = "unknown"  # pylint: disable=protected-access
    parameter.grad = torch.ones_like(parameter)

    with pytest.raises(ValueError, match="momentum_mode"):
        optimizer.step()
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


@pytest.mark.parametrize("fsdp_rank", [0, 20])
@pytest.mark.parametrize("fake", [False, True])
def test_muon_metadata_handles_empty_fsdp_shards_before_tp(fsdp_rank, fake):
    """FSDP gathers only TP-local rows, including ranks with empty shards."""
    install_optimizer_patches()
    layout = Layout((64, 2), ("fsdp", "tp"), init_backend=False)
    layout.set_placements((StridedShard(0, split_factor=2, uneven_shard=True), Shard(0)))
    layout.placement_to_tensor_map(2)
    mesh = MagicMock()
    mesh.get_coordinate.return_value = (fsdp_rank, 0)
    mesh.size.side_effect = lambda dim: (64, 2)[dim]
    spec = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0), (1, 0)), replicate_mesh_dims=())
    groups = (MagicMock(), MagicMock())
    with FakeTensorMode() if fake else nullcontext():
        local = torch.empty((1 if fsdp_rank < 16 else 0, 4))
        parameter = MagicMock(data=local, shape=(32, 4))
        parameter.layout = layout
        parameter.device_mesh = mesh
        parameter._global_shape = (32, 4)
        group = HSDPCommGroup(comm_key=None, layout_spec=spec, shard_pgs=groups,
                              records=[ParamRecord(index=0, param=parameter)])
        with patch("hyper_parallel.core.optimizer.muon_shard.dist.get_world_size", side_effect=[64, 2]), \
                patch("hyper_parallel.core.optimizer.muon_shard.dist.get_rank", side_effect=[fsdp_rank, 0]):
            meta = muon_shard.build_param_shard_metadata_for_group(group)[parameter]
        assert meta.stage_metas[0].split_sizes == (1,) * 16 + (0,) * 48
        assert meta.stage_metas[1].split_sizes == (16, 16)
        local_update = chunk_update_by_layout(torch.empty(32, 4), parameter, spec, meta)
        assert local_update.shape == local.shape


@pytest.mark.parametrize("fake", [False, True])
def test_muon_reshape_uses_untyped_storage_identity(fake):
    """Views share storage while clones remain distinguishable under FakeTensor."""
    optimizer = object.__new__(Muon)
    with FakeTensorMode() if fake else nullcontext():
        parameter = torch.nn.Parameter(torch.empty(4, 4))
        parameter.model_name = "weight"
        reshape_input = torch.empty(4, 4)

        optimizer.reshape_fn = lambda _, value: [value[:2]]
        working, reshaped = optimizer._reshape_ns_input(parameter, reshape_input)
        assert reshaped[0].untyped_storage() is working.untyped_storage()

        optimizer.reshape_fn = lambda _, value: [value.clone()]
        with pytest.raises(ValueError, match="share storage"):
            optimizer._reshape_ns_input(parameter, reshape_input)


def test_fake_subgroup_creation_uses_local_rank_membership():
    """Fake process groups create only the subgroup owned by this virtual rank."""
    install_optimizer_patches()
    optimizer = object.__new__(BaseDistributedOptimizer)
    optimizer._split_sub_pg_cache = {}
    parent_group = MagicMock()
    subgroup = MagicMock()
    with patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_process_group_ranks",
            return_value=[0, 1, 2, 3],
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_backend",
            return_value="fake",
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_rank",
            return_value=1,
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.new_group",
            return_value=subgroup,
    ) as new_group, patch(
            "hyper_parallel.core.optimizer.optimizer.dist.all_gather_into_tensor",
    ) as all_gather:
        result = optimizer._get_or_create_sub_pg(parent_group, 2)

    assert result is subgroup
    new_group.assert_called_once_with(ranks=[0, 1], use_local_synchronization=True)
    all_gather.assert_not_called()
