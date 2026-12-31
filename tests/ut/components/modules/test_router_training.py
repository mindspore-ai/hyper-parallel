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
"""Training and initialization contracts for the unified Gate family."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.losses.aux_loss import (
    aux_loss_scale_context, bind_aux_loss_scale, global_load_balancing_loss,
    load_balancing_loss, sequence_load_balancing_loss,
)
from hyper_parallel.components.modules import Gate
from hyper_parallel.components.modules.moe import router as router_module
from hyper_parallel.components.modules.moe.router import Gate as CanonicalGate
from hyper_parallel.components.modules.moe.router import balanced_expert_indices
from hyper_parallel.components.modules.moe.moe_utils import (
    accumulate_router_load, router_sharding,
)
from hyper_parallel.core.activation_memory.api import checkpoint as hp_checkpoint
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding, validate_parallel_module
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from tests.common.mark_utils import arg_mark
from tests.common.op_precision import assert_precision


def _router(**settings):
    """Create the public Gate with model-level training flags."""
    config = GateConfig(4, 4, 1, scoring_func="softmax", normalize_topk=False)
    return Gate(config=config, context={"module_configs": (SimpleNamespace(**settings),)})


def _outputs(member, hidden, **metadata):
    """Return learned weights and actual expert IDs from the Gate contract."""
    return member(hidden, **metadata)[1:]


class TestRouterTraining(unittest.TestCase):
    """Verify actual-route accounting, independent composition and borrowed meshes."""

    def test_packed_documents_share_one_router_row(self) -> None:
        """Feature: Megatron packed sequence loss.
        Description: Two documents prefer opposite experts in one physical row.
        Expectation: The row is balanced and its auxiliary gradient vanishes.
        """
        config = GateConfig(2, 2, 1, scoring_func="softmax", normalize_topk=False)
        member = Gate(config=config, context={"module_configs": (SimpleNamespace(moe_aux_loss_coeff=.1),)})
        with torch.no_grad():
            member.weight.copy_(torch.eye(2))
        hidden = torch.tensor([[[.9, .1], [.9, .1], [.1, .9], [.1, .9]]]).log().requires_grad_()
        weights, _ = _outputs(member, hidden, sequence_ids=torch.tensor([[0, 0, 1, 1]]), num_sequences=2)
        (weights.sum() * 0).backward()
        torch.testing.assert_close(member.last_aux_loss, torch.tensor(1.))
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))

    def test_custom_loop_reduces_once_per_group_per_microbatch(self) -> None:
        """Feature: Distributed auxiliary scaling in a custom training loop.
        Description: Share CP and TP across eight layers and weight two microbatches differently.
        Expectation: Each group reduces the current multiplier once per backward.
        """
        groups = (object(), object())
        layers = [_router(moe_aux_loss_coeff=.1) for _ in range(8)]
        for layer in layers:
            layer.sequence_partition_groups = groups
        for scale in (.25, .75):
            with aux_loss_scale_context():
                hidden = torch.randn(2, 4, 4, requires_grad=True)
                with patch("torch.distributed.all_reduce"):
                    loss = sum(_outputs(layer, hidden)[0].sum() for layer in layers)
                bind_aux_loss_scale(loss)
                with patch("torch.distributed.all_reduce") as reduce:
                    (loss * scale).backward()
                self.assertEqual([call.kwargs["group"] for call in reduce.call_args_list], list(groups))
                for call in reduce.call_args_list:
                    torch.testing.assert_close(call.args[0], torch.tensor(scale))

    def setUp(self) -> None:
        """Keep RNG and checkpoint device state local to CPU cases."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")
        torch.manual_seed(38)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_training_features_default_to_disabled(self) -> None:
        """Feature: Explicit router training opt-in.
        Description: HF's enclosing-model loss default must not enable a second family loss.
        Expectation: Gate defaults to zero coefficients and no correction parameter.
        """
        member = _router(router_aux_loss_coef=.001)
        self.assertEqual(member.aux_loss_coeff, 0.)
        self.assertEqual(member.expert_bias_update_rate, 0.)
        self.assertFalse(member.enable_expert_bias)
        self.assertIsNone(getattr(member, "bias", None))
        _outputs(member, torch.randn(2, 3, 4))
        self.assertIsNone(member.last_aux_loss)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_canonical_options_override_legacy_fields_including_disabled_values(self) -> None:
        """Feature: Canonical router option names.
        Description: Read old configs while allowing explicit new zero/False values to disable features.
        Expectation: Gate prefers canonical fields and preserves old-config compatibility.
        """
        legacy_options = (
            {"router_fix_router": True, "router_aux_loss_coeff": .1, "router_bias_update_rate": .01},
            {"fix_router": True, "aux_loss_coeff": .1, "expert_bias_update_rate": .01},
        )
        canonical = {
            "moe_router_force_load_balancing": False, "moe_aux_loss_coeff": 0., "moe_router_bias_update_rate": 0.,
        }
        for legacy in legacy_options:
            with self.subTest(legacy=legacy):
                original = _router(**legacy)
                self.assertTrue(original.fix_router)
                self.assertEqual(original.aux_loss_coeff, .1)
                self.assertEqual(original.expert_bias_update_rate, .01)
                member = _router(**dict(legacy, **canonical))
                self.assertFalse(member.fix_router)
                self.assertEqual(member.aux_loss_coeff, 0.)
                self.assertEqual(member.expert_bias_update_rate, 0.)
                self.assertFalse(member.enable_expert_bias)

    def test_auxiliary_selection_ignores_bias_unless_router_is_fixed(self) -> None:
        """Feature: Auxiliary expert selection with fixed routing.
        Description: Compare both gate variants against explicit losses with a dominant selection bias.
        Expectation: Auxiliary IDs ignore bias unless fixed; load counts always follow actual dispatch.
        """
        config = GateConfig(4, 4, 1, scoring_func="softmax", normalize_topk=False)
        for megakernel in (False, True):
            optimized_modules = {"gate": {"implementation": "mega" if megakernel else "local"}}
            for fixed in (False, True):
                with self.subTest(megakernel=megakernel, fixed=fixed):
                    settings = {"moe_router_force_load_balancing": fixed, "moe_aux_loss_coeff": .07,
                                "moe_router_bias_update_rate": .01, "optimized_modules": optimized_modules}
                    member = Gate(config=config, context={"module_configs": (SimpleNamespace(**settings),)})
                    reference_config = SimpleNamespace(moe_router_bias_update_rate=.01,
                                                       optimized_modules=optimized_modules)
                    reference = Gate(config=config, context={"module_configs": (reference_config,)})
                    with torch.no_grad():
                        member.weight.copy_(torch.eye(4) * 3)
                        member.bias.copy_(torch.tensor([0., 20., 0., 0.]))
                        reference.weight.copy_(member.weight)
                        reference.bias.copy_(member.bias)
                    hidden = torch.tensor([[2., .3, .1, .1], [1., .2, .1, .1], [3., .1, .2, .1]],
                                          requires_grad=True)
                    other = hidden.detach().clone().requires_grad_()
                    valid = torch.tensor([True, False, True])
                    weights, ids = _outputs(member, hidden, token_mask=valid)
                    expected_weights, learned_ids = _outputs(reference, other)
                    torch.testing.assert_close(learned_ids, torch.ones(3, 1, dtype=torch.long))
                    torch.testing.assert_close(ids, torch.tensor([[0], [1], [2]]) if fixed else learned_ids)
                    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
                    scores = (other @ reference.weight.T).softmax(-1)
                    fraction = torch.tensor([.5, 0., .5, 0.]) if fixed else torch.tensor([1., 0., 0., 0.])
                    explicit_loss = 4 * (fraction * scores[valid].mean(0)).sum()
                    biased_loss = 4 * scores[valid, 1].mean()
                    torch.testing.assert_close(member.last_aux_loss, explicit_loss, rtol=1e-6, atol=1e-7)
                    self.assertFalse(torch.isclose(member.last_aux_loss, biased_loss),
                                     f"Expected auxiliary loss {explicit_loss}, got biased-dispatch loss {biased_loss}")
                    (weights.sum() * 0).backward()
                    (.07 * explicit_loss).backward()
                    torch.testing.assert_close(hidden.grad, other.grad, rtol=1e-6, atol=1e-7)
                    torch.testing.assert_close(member.weight.grad, reference.weight.grad, rtol=1e-6, atol=1e-7)
                    counts = torch.tensor([1, 0, 1, 0]) if fixed else torch.tensor([0, 2, 0, 0])
                    torch.testing.assert_close(member.tokens_per_expert, counts)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_auxiliary_loss_and_gradient_use_fixed_dispatch_ids(self) -> None:
        """Feature: Fixed routing and auxiliary loss.
        Description: Force learned expert zero, then compare post-fix loss/gradient with an explicit formula.
        Expectation: Learned weights stay unchanged while both auxiliary counts and gradients use fixed IDs.
        """
        member = _router(moe_router_force_load_balancing=True, moe_aux_loss_coeff=.07)
        reference = _router()
        with torch.no_grad():
            member.weight.copy_(torch.eye(4) * 3)
            reference.weight.copy_(member.weight)
        hidden = torch.tensor([[2., .3, .1, .1], [1., .2, .1, .1], [3., .1, .2, .1]], requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        expected_weights, learned_ids = _outputs(reference, other)
        weights, fixed_ids = _outputs(member, hidden)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        self.assertTrue(torch.equal(learned_ids, torch.zeros_like(learned_ids)))
        self.assertTrue(torch.equal(fixed_ids, torch.tensor([[0], [1], [2]])))
        scores = (other @ reference.weight.T).float().softmax(-1)
        fraction = torch.tensor([1/3, 1/3, 1/3, 0.])
        explicit_loss = 4 * (fraction * (scores / scores.sum(-1, keepdim=True)).mean(0)).sum()
        learned_loss = 4 * scores[:, 0].mean()
        torch.testing.assert_close(member.last_aux_loss, explicit_loss, rtol=1e-6, atol=1e-7)
        self.assertFalse(torch.isclose(member.last_aux_loss, learned_loss))
        (weights.sum() * 0).backward()
        (.07 * explicit_loss).backward()
        torch.testing.assert_close(hidden.grad, other.grad, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(member.weight.grad, reference.weight.grad, rtol=1e-6, atol=1e-7)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_aux_free_counts_once_per_backward_with_masks_and_checkpoint(self) -> None:
        """Feature: Aux-loss-free step state.
        Description: Accumulate two microbatches with padding masks and both checkpoint modes.
        Expectation: Actual post-fix IDs are counted once; a step updates standard bias then clears counts.
        """
        for replay in (None, False, True):
            with self.subTest(replay=replay):
                member = _router(moe_router_force_load_balancing=True, moe_router_bias_update_rate=.01)
                valid = torch.tensor([[True, True, False]])

                def forward(states: torch.Tensor, router: torch.nn.Module = member,
                            token_mask: torch.Tensor = valid) -> torch.Tensor:
                    """Route one microbatch with padding metadata.

                    Args:
                        states: Local token activations.
                    """
                    return _outputs(router, states, token_mask=token_mask)[0]

                for _ in range(2):
                    hidden = torch.randn(1, 3, 4, requires_grad=True)
                    weights = forward(hidden) if replay is None else checkpoint(forward, hidden,
                                                                              use_reentrant=replay)
                    weights.sum().backward()
                torch.testing.assert_close(member.tokens_per_expert, torch.tensor([2, 2, 0, 0]))
                monitor = MoEMonitorCallback(member)
                monitor.on_step_end()
                torch.testing.assert_close(member.bias, torch.tensor([-.01, -.01, .01, .01]), rtol=0, atol=0)
                self.assertFalse(hasattr(member, "bias_vl"))
                self.assertEqual(member.tokens_per_expert.count_nonzero(), 0)
                self.assertFalse(member.bias.requires_grad)
                self.assertNotIn("tokens_per_expert", member.state_dict())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_loss_scaling_and_packed_sequences_follow_explicit_objective(self) -> None:
        """Feature: Packed sequence auxiliary gradients and gradient scaling.
        Description: Bind a scaled task objective with explicit sequence metadata and masked padding.
        Expectation: Injected gradients equal the same scaled sum of task and sequence auxiliary losses.
        """
        member, reference = _router(moe_aux_loss_coeff=.03), _router()
        reference.weight.data.copy_(member.weight)
        hidden = torch.randn(4, 4, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        sequence_ids = torch.tensor([0, 0, 1, 1])
        mask = torch.tensor([True, False, True, True])
        with aux_loss_scale_context():
            weights, _ = _outputs(member, hidden, token_mask=mask, sequence_ids=sequence_ids, num_sequences=2)
            loss = weights.square().sum()
            bind_aux_loss_scale(loss)
            (loss * .125).backward()
        expected_weights, ids = _outputs(reference, other)
        scores = (other @ reference.weight.T).float().softmax(-1)
        auxiliary = sequence_load_balancing_loss(scores, ids, torch.zeros_like(sequence_ids), 1, mask)
        ((expected_weights.square().sum() + .03 * auxiliary) * .125).backward()
        torch.testing.assert_close(hidden.grad, other.grad, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=1e-7, rtol=1e-6)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_family_statistics_binding_and_metadata_slice(self) -> None:
        """Feature: Model-independent statistics mesh binding.
        Description: Bind distinct DP/CP/TP axes and TP-extended EP owners, then pass gathered metadata.
        Expectation: No duplicate EP reduction, complete replicated state, and the matching local TP mask.
        """
        axes = {name: SimpleNamespace(size=lambda: 2, get_group=lambda name=name: name,
                                      get_local_rank=lambda: 1) for name in ("dp", "cp", "tp")}

        class DeviceMesh(dict):
            """Existing named axes; no process group construction in this test."""
            mesh_dim_names = ("dp", "cp", "tp")

        mesh = SimpleNamespace(device_mesh=DeviceMesh(axes), sequence_parallel=False, ep_size=2,
                               fsdp_moe_mesh={"ep": SimpleNamespace(size=lambda: 4)})
        member = _router(moe_router_force_load_balancing=True, moe_router_bias_update_rate=.01)
        member.bind_parallel(ParallelBinding(MeshBinding(mesh)))
        self.assertEqual(member.router_ep_size, 4)
        self.assertEqual(member.sequence_partition_groups, ("cp", "tp"))
        self.assertEqual(member.expert_bias_update_groups, ("dp", "cp", "tp"))
        sharding = router_sharding(module=member, module_fqn="gate", member=None, context=None)
        validate_parallel_module(member, member.parallel_module_spec(), sharding, None)
        sharding.params[next(iter(sharding.params))] = {"tp": Shard(0)}
        with self.assertRaisesRegex(ValueError, "replicated"):
            validate_parallel_module(member, member.parallel_module_spec(), sharding, None)
        weights, ids = _outputs(member, torch.randn(1, 2, 4),
                                token_mask=torch.tensor([[True, True, False, True]]))
        weights.sum().backward()
        torch.testing.assert_close(ids, torch.tensor([[0], [1]]))
        torch.testing.assert_close(member.tokens_per_expert, torch.tensor([0, 1, 0, 0]))
        with patch("hyper_parallel.components.modules.moe.moe_utils.dist.all_reduce") as reduce:
            MoEMonitorCallback(member, dp_group="fallback").on_step_end()
        self.assertEqual([call.kwargs["group"] for call in reduce.call_args_list], ["dp", "cp", "tp"])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_public_compatibility_adoption_and_fp32_state(self) -> None:
        """Feature: Public and compatibility imports plus source state adoption.
        Description: Adopt new family members with enabled balancing and convert model dtype.
        Expectation: Imports identify one factory; weights/counters/bias are retained and bias stays FP32.
        """
        self.assertIs(CanonicalGate, Gate)
        source = _router(moe_router_bias_update_rate=.01)
        target = Gate(module=source)
        self.assertIs(target.weight, source.weight)
        self.assertIs(target.tokens_per_expert, source.tokens_per_expert)
        self.assertIs(target.bias, source.bias)
        value = torch.tensor([.012345, -.345678, .456789, -.567891])
        target.bias.data.copy_(value)
        target.to(dtype=torch.bfloat16)
        self.assertEqual(target.bias.dtype, torch.float32)
        torch.testing.assert_close(target.bias, value, rtol=0, atol=0)
        transforms = target.make_transforms()
        names = {name for name, _ in target.named_parameters()}
        self.assertEqual({item.source_patterns[0] for item in transforms}, names)
        for item in transforms:
            self.assertEqual(item.source_patterns, item.target_patterns)
        target.reset_parameters()
        self.assertEqual(target.bias.count_nonzero(), 0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_checkpoint_import_derives_missing_correction_bias(self) -> None:
        """Feature: Router checkpoint conversion.
        Description: Import a projection-only checkpoint without depending on a model router adapter.
        Expectation: Projection storage is preserved, new bias is zero, and resume keeps saved bias.
        """
        member = _router(moe_router_bias_update_rate=.001)
        projection = member.weight
        source = torch.randn_like(projection)
        operation = member.make_transforms()[0].operations[0]
        state = operation.convert({"weight": [source]}, ["weight"], ["weight", "bias"])
        self.assertIs(state["weight"], source)
        self.assertEqual(state["bias"].dtype, torch.float32)
        torch.testing.assert_close(state["bias"], torch.zeros(4), rtol=0, atol=0)
        member.load_state_dict(state, strict=True)
        self.assertIs(member.weight, projection)
        torch.testing.assert_close(member.weight, source, rtol=0, atol=0)
        state["bias"] = torch.full_like(member.bias, .25)
        member.load_state_dict(state, strict=True)
        torch.testing.assert_close(member.bias, state["bias"], rtol=0, atol=0)
        exported = operation.reverse_op.convert(state, ["weight", "bias"], ["weight"])
        self.assertEqual(set(exported), {"weight"})
        self.assertIs(exported["weight"], source)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_checkpoint_adoption_preserves_existing_correction_bias(self) -> None:
        """Feature: Router checkpoint conversion.
        Description: Adopt a family member whose checkpoint already owns correction state.
        Expectation: Identity conversions preserve the existing nonzero correction bias.
        """
        source = _router(moe_router_bias_update_rate=.001)
        source.bias.data.fill_(.25)
        member = Gate(module=source)
        self.assertTrue(member.source_has_correction_bias)
        for rule in member.make_transforms():
            self.assertEqual(rule.source_patterns, rule.target_patterns)
        member.load_state_dict(source.state_dict(), strict=True)
        torch.testing.assert_close(member.bias, source.bias, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_disabled_eval_and_invalid_configuration(self) -> None:
        """Feature: Opt-in router features and boundary validation.
        Description: Evaluate disabled/enabled gates and malformed masks, flags and fixed-route dimensions.
        Expectation: Defaults keep original math; evaluation has no training side effects and invalid inputs fail.
        """
        member = Gate(config=GateConfig(4, 4, 1, normalize_topk=False))
        hidden = torch.randn(3, 4)
        logits, weights, ids = member(hidden)
        scores = torch.sigmoid((hidden @ member.weight.T))
        expected_ids = scores.topk(1, sorted=False).indices
        torch.testing.assert_close(logits, (hidden @ member.weight.T), rtol=0, atol=0)
        torch.testing.assert_close(weights, scores.gather(1, expected_ids), rtol=0, atol=0)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        for settings in ({"moe_router_force_load_balancing": "false"}, {"moe_aux_loss_coeff": -1},
                         {"moe_router_bias_update_rate": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                _router(**settings)
        with self.assertRaisesRegex(ValueError, "divisible"):
            balanced_expert_indices(torch.zeros(3, 1, dtype=torch.int64), 4, 3)
        with self.assertRaisesRegex(ValueError, "token_mask"):
            member(hidden, token_mask=torch.ones(3))
        member = _router(moe_aux_loss_coeff=.1, moe_router_bias_update_rate=.01).eval()
        member(hidden)[1].sum().backward()
        self.assertIsNone(member.last_aux_loss)
        self.assertEqual(member.tokens_per_expert.count_nonzero(), 0)
        with self.assertRaisesRegex(TypeError, "model routers"):
            Gate(module=torch.nn.Linear(4, 4))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_meta_materialization_restores_state_and_empty_auxiliary_is_zero(self) -> None:
        """Feature: Router training state materialization.
        Description: Materialize meta members and rebuild counts without altering checkpoint parameters.
        Expectation: Own biases reset to zero, buffers rebuild to zero, and empty auxiliary inputs are finite.
        """
        with torch.device("meta"):
            member = _router(moe_aux_loss_coeff=.1, moe_router_bias_update_rate=.01)
        self.assertTrue(member.bias.is_meta)
        member.to_empty(device="cpu")
        member.reset_parameters()
        self.assertEqual(member.bias.count_nonzero(), 0)
        member.bias.data.fill_(.123)
        member.tokens_per_expert.fill_(87)
        rebuild_materialized_state(member, MaterializationContext("checkpoint_load", torch.device("cpu")))
        self.assertEqual(member.tokens_per_expert.count_nonzero(), 0)
        torch.testing.assert_close(member.bias, torch.full((4,), .123), rtol=0, atol=0)
        weights, ids = _outputs(member, torch.empty(0, 4))
        self.assertEqual(weights.shape, (0, 1))
        self.assertEqual(ids.shape, (0, 1))
        self.assertEqual(member.last_aux_loss, 0)
        weights.sum().backward()
        self.assertEqual(member.tokens_per_expert.count_nonzero(), 0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_int32_native_ids_accumulate_int64_counts(self) -> None:
        """Feature: Native fused gate ID compatibility.
        Description: Feed int32 IDs to the shared backward load accountant without modality metadata.
        Expectation: Scatter indices and updates use int64 while original routing weight gradients remain exact.
        """
        ids = torch.tensor([[0, 2], [0, 1]], dtype=torch.int32)
        weights = torch.randn(2, 2, requires_grad=True)
        counts = torch.zeros(4, dtype=torch.int64)
        accumulate_router_load(weights, ids, None, counts).sum().backward()
        torch.testing.assert_close(counts, torch.tensor([2, 1, 1, 0]))
        torch.testing.assert_close(weights.grad, torch.ones_like(weights), rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_mega_torch_variant_shares_training_semantics(self) -> None:
        """Feature: Gate execution variants share optional training features.
        Description: Compare ordinary and MegaGate CPU paths with fixed IDs and both balancing features.
        Expectation: Outputs, gradients and backward counts agree without importing the optional native backend.
        """
        config = GateConfig(4, 4, 2, scoring_func="sqrtsoftplus")
        context = {"module_configs": (SimpleNamespace(moe_router_force_load_balancing=True,
                    moe_aux_loss_coeff=.01, moe_router_bias_update_rate=.001),)}
        left = Gate(config=config, context=context)
        mega_config = SimpleNamespace(**vars(config), optimized_modules={"gate": {"implementation": "mega"}})
        right = Gate(config=mega_config, context=context)
        right.load_state_dict(left.state_dict())
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        actual, expected = left(hidden), right(other)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        actual[1].square().sum().backward()
        expected[1].square().sum().backward()
        assert_precision(hidden.grad, other.grad, dtype=torch.float32, backward=True, label="router/input")
        assert_precision(left.weight.grad, right.weight.grad, dtype=torch.float32,
                         backward=True, label="router/weight")
        torch.testing.assert_close(left.tokens_per_expert, right.tokens_per_expert)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_mega_vision_selection_keeps_standard_training_state(self) -> None:
        """Feature: MegaGate vision selection compatibility.
        Description: Compare visual selection with an explicit correction bias on the ordinary Gate.
        Expectation: Outputs and gradients match exactly; common load state stays [E] and bias_vl stays FP32.
        """
        config = GateConfig(4, 4, 2, scoring_func="sqrtsoftplus", vision_enabled=True)
        context = {"module_configs": (SimpleNamespace(moe_aux_loss_coeff=.01),)}
        reference = Gate(config=config, context=context)
        context = {"module_configs": (SimpleNamespace(moe_aux_loss_coeff=.01, moe_router_bias_update_rate=.001),)}
        mega_config = SimpleNamespace(**vars(config), optimized_modules={"gate": {"implementation": "mega"}})
        member = Gate(config=mega_config, context=context)
        with torch.no_grad():
            member.weight.copy_(reference.weight)
            member.bias.copy_(torch.tensor([.1, -.3, .2, -.1]))
            member.bias_vl.copy_(torch.tensor([-.2, .3, -.1, .1]))
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        mask = torch.tensor([[True, False, True], [False, True, False]])
        correction = torch.where(mask.reshape(-1, 1), member.bias_vl, member.bias).detach()
        actual, expected = member(hidden, mask), reference(other, correction_bias=correction)
        for result, value in zip(actual, expected):
            torch.testing.assert_close(result, value, rtol=0, atol=0)
        actual[1].square().sum().backward()
        expected[1].square().sum().backward()
        assert_precision(hidden.grad, other.grad, dtype=torch.float32, backward=True, label="router/input")
        assert_precision(member.weight.grad, reference.weight.grad, dtype=torch.float32,
                         backward=True, label="router/weight")
        torch.testing.assert_close(member.tokens_per_expert, torch.bincount(actual[2].flatten(), minlength=4))
        biases = {name: getattr(member, name).detach().clone() for name in member.fp32_parameter_names}
        member.to(dtype=torch.bfloat16)
        for name, bias in biases.items():
            self.assertEqual(getattr(member, name).dtype, torch.float32)
            torch.testing.assert_close(getattr(member, name), bias, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_aux_loss_mode_matches_microbatch_switch_reference(self) -> None:
        """Feature: Micro-batch Switch aux_loss in Gate.
        Description: Run Gate with moe_router_load_balancing_type='aux_loss' across all scoring functions and masks.
        Expectation: Loss, hidden grad and weight grad match the explicit micro-batch Switch objective.
        """
        for scoring in ("softmax", "sigmoid", "sqrtsoftplus"):
            with self.subTest(scoring=scoring):
                config = GateConfig(4, 4, 2, scoring_func=scoring)
                settings = {"moe_router_load_balancing_type": "aux_loss", "moe_aux_loss_coeff": 0.05}
                member = Gate(config=config, context={"module_configs": (SimpleNamespace(**settings),)})
                reference = Gate(config=config)
                reference.weight.data.copy_(member.weight)
                hidden = torch.randn(2, 3, 4, requires_grad=True)
                other = hidden.detach().clone().requires_grad_()
                mask = torch.tensor([[True, True, False], [True, False, True]])
                with aux_loss_scale_context():
                    _, weights, _ = member(hidden, token_mask=mask)
                    loss = weights.square().sum()
                    bind_aux_loss_scale(loss)
                    (loss * 0.5).backward()
                ref_logits, ref_weights, ref_ids = reference(other)
                if scoring == "softmax":
                    scores = ref_logits.softmax(-1)
                elif scoring == "sigmoid":
                    scores = ref_logits.sigmoid()
                else:
                    scores = torch.nn.functional.softplus(ref_logits).sqrt()  # pylint: disable=not-callable
                expected_aux = load_balancing_loss(scores, ref_ids, mask.reshape(-1))
                ((ref_weights.square().sum() + 0.05 * expected_aux) * 0.5).backward()
                torch.testing.assert_close(member.last_aux_loss, expected_aux.detach(), atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(hidden.grad, other.grad, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=1e-6, rtol=1e-5)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_none_load_balancing_type_disables_aux_loss(self) -> None:
        """Feature: Explicit load_balancing_type='none'.
        Description: Configure load_balancing_type='none' even with a positive aux_loss_coeff.
        Expectation: Auxiliary loss stays disabled and adds no gradient.
        """
        member = _router(moe_router_load_balancing_type="none", moe_aux_loss_coeff=0.2)
        reference = _router()
        reference.weight.data.copy_(member.weight)
        self.assertFalse(member.aux_loss_enabled)
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        _outputs(member, hidden)[0].square().sum().backward()
        _outputs(reference, other)[0].square().sum().backward()
        self.assertIsNone(member.last_aux_loss)
        torch.testing.assert_close(hidden.grad, other.grad, atol=0, rtol=0)
        torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=0, rtol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_global_aux_loss_accumulates_across_microbatches_recompute_and_resets(self) -> None:
        """Feature: Qwen3 global_aux_loss lifecycle with gradient accumulation and checkpoint replay.
        Description: Run 3 microbatches under eager and both checkpoint modes, then reset via MoEMonitorCallback.
        Expectation: ga_steps increments once per microbatch, gradients match exact oracle, and step-end resets state.
        """
        for replay in (None, False, True):
            with self.subTest(replay=replay):
                torch.manual_seed(77)
                config = GateConfig(4, 4, 2, scoring_func="softmax")
                settings = {"moe_router_load_balancing_type": "global_aux_loss", "moe_aux_loss_coeff": 0.04}
                member = Gate(config=config, context={"module_configs": (SimpleNamespace(**settings),)})
                reference = Gate(config=config)
                reference.weight.data.copy_(member.weight)
                self.assertNotIn("global_tokens_per_expert", member.state_dict())
                self.assertNotIn("ga_steps", member.state_dict())

                microbatches = [
                    (torch.randn(2, 3, 4), torch.tensor([[True, True, False], [True, True, True]])),
                    (torch.randn(2, 3, 4), torch.tensor([[True, False, True], [True, True, True]])),
                    (torch.randn(2, 3, 4), torch.tensor([[True, True, True], [False, True, True]])),
                ]
                running_counts = torch.zeros(4, dtype=torch.int64)
                for step_idx, (batch_x, mask) in enumerate(microbatches, start=1):
                    hidden = batch_x.clone().requires_grad_()
                    other = batch_x.clone().requires_grad_()

                    observed_recompute: list[bool] = []

                    def _make_forward(router: torch.nn.Module, token_mask: torch.Tensor,
                                     flags: list[bool]):
                        def _forward(states: torch.Tensor) -> torch.Tensor:
                            """Route one microbatch under optional HyperParallel checkpointing."""
                            flags.append(is_recomputing())
                            return _outputs(router, states, token_mask=token_mask)[0]
                        return _forward

                    forward = _make_forward(member, mask, observed_recompute)

                    with aux_loss_scale_context():
                        weights = (
                            forward(hidden) if replay is None
                            else hp_checkpoint(forward, hidden, use_reentrant=replay)
                        )
                        loss = weights.square().sum()
                        bind_aux_loss_scale(loss)
                        (loss / len(microbatches)).backward()

                    self.assertEqual(observed_recompute, [False] if replay is None else [False, True])
                    self.assertEqual(int(member.ga_steps.item()), step_idx)
                    ref_logits, ref_weights, ref_ids = reference(other)
                    scores = ref_logits.softmax(-1)
                    valid_flat = mask.reshape(-1)
                    running_counts += torch.bincount(
                        ref_ids[valid_flat].reshape(-1), minlength=4,
                    ).to(torch.int64)
                    torch.testing.assert_close(member.global_tokens_per_expert, running_counts)
                    avg_counts = running_counts.float() / step_idx
                    expected_aux = global_load_balancing_loss(
                        scores, avg_counts, int(valid_flat.sum().item()), valid_flat, top_k=2,
                    )
                    ((ref_weights.square().sum() + 0.04 * expected_aux) / len(microbatches)).backward()
                    torch.testing.assert_close(member.last_aux_loss, expected_aux.detach(), atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(hidden.grad, other.grad, atol=1e-6, rtol=1e-5)

                torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=1e-6, rtol=1e-5)
                member.to(dtype=torch.bfloat16)
                self.assertEqual(member.global_tokens_per_expert.dtype, torch.int64)
                self.assertEqual(member.ga_steps.dtype, torch.int64)
                MoEMonitorCallback(member).on_step_end()
                self.assertEqual(int(member.ga_steps.item()), 0)
                self.assertEqual(member.global_tokens_per_expert.count_nonzero(), 0)

        with torch.device("meta"):
            meta_member = _router(moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=0.01)
        meta_member.to_empty(device="cpu")
        meta_member.reset_parameters()
        meta_member.global_tokens_per_expert.fill_(9)
        meta_member.ga_steps.fill_(3)
        rebuild_materialized_state(meta_member, MaterializationContext("checkpoint_load", torch.device("cpu")))
        self.assertEqual(int(meta_member.ga_steps.item()), 0)
        self.assertEqual(meta_member.global_tokens_per_expert.count_nonzero(), 0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_independent_enable_expert_bias_and_frozen_mode(self) -> None:
        """Feature: Independent moe_router_enable_expert_bias and frozen bias mode.
        Description: Enable bias with rate=0, disable bias with rate>0, and freeze an active router.
        Expectation: Creation, routing selection, and update freezing follow explicit flags cleanly.
        """
        enabled_zero_rate = _router(moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.0)
        self.assertTrue(enabled_zero_rate.enable_expert_bias)
        self.assertIsNotNone(getattr(enabled_zero_rate, "bias", None))
        with torch.no_grad():
            enabled_zero_rate.bias.copy_(torch.tensor([0., 10., 0., 0.]))
        weights, ids = _outputs(enabled_zero_rate, torch.randn(2, 3, 4, requires_grad=True))
        torch.testing.assert_close(ids, torch.ones_like(ids))
        weights.sum().backward()
        before = enabled_zero_rate.bias.clone()
        MoEMonitorCallback(enabled_zero_rate).on_step_end()
        torch.testing.assert_close(enabled_zero_rate.bias, before, atol=0, rtol=0)
        self.assertEqual(enabled_zero_rate.tokens_per_expert.count_nonzero(), 0)

        explicit_disabled = _router(moe_router_enable_expert_bias=False, moe_router_bias_update_rate=0.01)
        self.assertFalse(explicit_disabled.enable_expert_bias)
        self.assertIsNone(getattr(explicit_disabled, "bias", None))

        frozen = _router(moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.05)
        frozen.frozen_expert_bias = True
        with torch.no_grad():
            frozen.bias.copy_(torch.tensor([0.1, -0.1, 0.2, -0.2]))
        frozen_before = frozen.bias.clone()
        _outputs(frozen, torch.randn(2, 3, 4, requires_grad=True))[0].sum().backward()
        self.assertEqual(frozen.tokens_per_expert.count_nonzero(), 0)
        MoEMonitorCallback(frozen).on_step_end()
        torch.testing.assert_close(frozen.bias, frozen_before, atol=0, rtol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_loss_free_bias_and_seq_aux_use_distinct_expert_ids(self) -> None:
        """Feature: Loss-free routing combined with seq_aux_loss.
        Description: Configure 8 experts, sigmoid scoring, correction bias and seq_aux_loss.
        Expectation: Dispatch follows biased top-k, aux loss uses unbiased top-k, and bias counts dispatch.
        """
        config = SimpleNamespace(
            hidden_size=4, num_experts=8, top_k=2, scoring_func="sigmoid",
            routed_scaling_factor=2.5, normalize_topk=True, sorted_indices=False,
            initializer_range=0.02,
            moe_router_load_balancing_type="seq_aux_loss", moe_aux_loss_coeff=0.02,
            moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.005,
        )
        member = Gate(config=config)
        with torch.no_grad():
            member.bias.copy_(torch.tensor([0.5, 0.4, -0.5, -0.4, 0.3, 0.2, -0.3, -0.2]))
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        logits, weights, indices = member(hidden)

        ref_logits = other.reshape(-1, 4).float() @ member.weight.detach().float().T
        ref_scores = ref_logits.sigmoid()
        selection = ref_scores + member.bias.float()
        expected_ids = selection.topk(2, dim=-1, sorted=False).indices
        expected_weights = ref_scores.gather(1, expected_ids)
        expected_weights = expected_weights / (expected_weights.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
        torch.testing.assert_close(indices.sort(-1).values, expected_ids.sort(-1).values)
        torch.testing.assert_close(
            weights.gather(1, indices.argsort(-1)),
            expected_weights.gather(1, expected_ids.argsort(-1)),
        )
        unbiased_ids = ref_scores.topk(2, dim=-1, sorted=False).indices
        seq_ids = torch.tensor([0, 0, 0, 1, 1, 1])
        expected_aux = sequence_load_balancing_loss(ref_scores, unbiased_ids, seq_ids, 2)
        torch.testing.assert_close(member.last_aux_loss, expected_aux.detach(), atol=1e-6, rtol=1e-5)
        (weights.sum() * 0).backward()
        (0.02 * expected_aux).backward()
        torch.testing.assert_close(hidden.grad, other.grad, atol=1e-6, rtol=1e-5)
        expected_counts = torch.bincount(indices.reshape(-1), minlength=8)
        torch.testing.assert_close(member.tokens_per_expert, expected_counts)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_invalid_load_balancing_config(self) -> None:
        """Feature: Configuration boundary validation for new balancing options.
        Description: Reject unknown balancing types, invalid coefficients and non-bool bias switches.
        Expectation: Each invalid configuration raises ValueError.
        """
        for bad in (
            {"moe_router_load_balancing_type": "unknown"},
            {"moe_router_load_balancing_type": 123},
            {"moe_router_load_balancing_type": []},
            {"moe_router_load_balancing_type": ["aux_loss", "aux_loss"], "moe_aux_loss_coeff": [0.01, 0.02]},
            {"moe_router_load_balancing_type": ["aux_loss", "bad"], "moe_aux_loss_coeff": [0.01, 0.02]},
            {"moe_router_load_balancing_type": ["aux_loss", "seq_aux_loss"], "moe_aux_loss_coeff": 0.01},
            {"moe_router_load_balancing_type": ["aux_loss", "seq_aux_loss"], "moe_aux_loss_coeff": [0.01]},
            {"moe_router_load_balancing_type": "aux_loss", "moe_aux_loss_coeff": [0.01]},
            {"moe_router_load_balancing_type": ["aux_loss"], "moe_aux_loss_coeff": [-0.01]},
            {"moe_router_enable_expert_bias": "true"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _router(**bad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_list_load_balancing_combines_all_losses_with_hyper_recompute(self) -> None:
        """Feature: Megatron-aligned list load-balancing configuration and HyperParallel recompute.
        Description: Configure [aux_loss, seq_aux_loss, global_aux_loss] with list coeffs plus loss-free
            under HyperParallel checkpointing (use_reentrant=False and True).
        Expectation: Per-type metrics, summed gradients, bias counts, and ga_steps match explicit references.
        """
        for replay in (None, False, True):
            with self.subTest(replay=replay):
                torch.manual_seed(91)
                config = GateConfig(4, 4, 2, scoring_func="softmax")
                settings = {
                    "moe_router_load_balancing_type": ["aux_loss", "seq_aux_loss", "global_aux_loss"],
                    "moe_aux_loss_coeff": [0.03, 0.05, 0.07],
                    "moe_router_enable_expert_bias": True,
                    "moe_router_bias_update_rate": 0.01,
                }
                member = Gate(config=config, context={"module_configs": (SimpleNamespace(**settings),)})
                self.assertEqual(member.get_aux_loss_coeff("aux_loss"), 0.03)
                self.assertEqual(member.get_aux_loss_coeff("seq_aux_loss"), 0.05)
                self.assertEqual(member.get_aux_loss_coeff("global_aux_loss"), 0.07)
                self.assertEqual(member.get_aux_loss_coeff("none"), 0.0)
                self.assertTrue(member.is_aux_loss_enabled())

                reference = Gate(config=config)
                reference.weight.data.copy_(member.weight)
                hidden = torch.randn(2, 3, 4, requires_grad=True)
                other = hidden.detach().clone().requires_grad_()
                mask = torch.tensor([[True, False, True], [True, True, True]])

                def _fwd(states: torch.Tensor, router: torch.nn.Module = member,
                         token_mask: torch.Tensor = mask) -> torch.Tensor:
                    return _outputs(router, states, token_mask=token_mask)[0]

                with aux_loss_scale_context():
                    weights = (
                        _fwd(hidden) if replay is None
                        else hp_checkpoint(_fwd, hidden, use_reentrant=replay)
                    )
                    loss = weights.square().sum()
                    bind_aux_loss_scale(loss)
                    (loss * 0.5).backward()

                self.assertEqual(int(member.ga_steps.item()), 1)
                ref_logits, ref_weights, ref_ids = reference(other)
                ref_scores = ref_logits.softmax(-1)
                valid_flat = mask.reshape(-1)
                seq_ids = torch.tensor([0, 0, 0, 1, 1, 1])
                expected_aux = load_balancing_loss(ref_scores, ref_ids, valid_flat)
                expected_seq = sequence_load_balancing_loss(ref_scores, ref_ids, seq_ids, 2, valid_flat)
                counts = torch.bincount(ref_ids[valid_flat].reshape(-1), minlength=4).float()
                expected_global = global_load_balancing_loss(
                    ref_scores, counts, int(valid_flat.sum().item()), valid_flat, top_k=2,
                )
                total_ref = ref_weights.square().sum() + (
                    0.03 * expected_aux + 0.05 * expected_seq + 0.07 * expected_global
                )
                (total_ref * 0.5).backward()

                torch.testing.assert_close(
                    member.last_aux_losses["aux_loss"], expected_aux.detach(), atol=1e-6, rtol=1e-5,
                )
                torch.testing.assert_close(
                    member.last_aux_losses["seq_aux_loss"], expected_seq.detach(), atol=1e-6, rtol=1e-5,
                )
                torch.testing.assert_close(
                    member.last_aux_losses["global_aux_loss"], expected_global.detach(), atol=1e-6, rtol=1e-5,
                )
                torch.testing.assert_close(
                    member.last_aux_loss,
                    (expected_aux + expected_seq + expected_global).detach(),
                    atol=1e-6,
                    rtol=1e-5,
                )
                torch.testing.assert_close(hidden.grad, other.grad, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(member.tokens_per_expert, counts.to(torch.int64))

        none_list = _router(moe_router_load_balancing_type=["none"])
        self.assertFalse(none_list.is_aux_loss_enabled())
        partial_list = _router(
            moe_router_load_balancing_type=["aux_loss", "seq_aux_loss"],
            moe_aux_loss_coeff=[0.0, 0.05],
        )
        self.assertTrue(partial_list.is_aux_loss_enabled())
        self.assertEqual(partial_list.get_aux_loss_coeff("aux_loss"), 0.0)
        self.assertEqual(partial_list.get_aux_loss_coeff("seq_aux_loss"), 0.05)

    def test_graph_callback_uses_reduced_metrics(self) -> None:
        """Chain functional SUM results across token groups and consume each metric once."""
        gate = _router()
        gate.pending_aux_metrics = {"seq_aux_loss": (torch.tensor(2.0), ("cp", "tp"))}
        monitor = MoEMonitorCallback(gate)
        module = "hyper_parallel.trainer.callbacks.moe_monitor_callback"
        with (
            patch(f"{module}._is_tracing_or_compiling", return_value=True),
            patch(f"{module}.differentiable_all_reduce", side_effect=lambda values, *_: values * 2) as reduce,
        ):
            monitor.sync_aux_loss_metrics()
            monitor.sync_aux_loss_metrics()
        self.assertEqual([call.args[1:] for call in reduce.call_args_list], [("sum", "cp"), ("sum", "tp")])
        torch.testing.assert_close(gate.last_aux_loss, torch.tensor(8.0))

    def test_callback_coalesces_metrics_by_actual_reduction_groups(self) -> None:
        """Feature: Detached auxiliary metrics across layers and loss types.
        Description: Two routers share CP and TP, while only global loss includes DP.
        Expectation: Five vector collectives suffice and repeated reads never communicate.
        """
        gates = torch.nn.ModuleList([
            _router(moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
                    moe_aux_loss_coeff=[0.1, 0.2, 0.3]) for _ in range(2)
        ])
        monitor = MoEMonitorCallback(gates)
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        local = []
        for gate in gates:
            gate.dp_groups = ("dp",)
            gate.sequence_partition_groups = ("cp", "tp")
            with patch("torch.distributed.all_reduce") as reduce:
                gate(hidden)
                self.assertTrue(all(call.args[0].ndim > 0 for call in reduce.call_args_list))
            self.assertIsNone(gate.last_aux_loss)
            local.append({name: value for name, (value, _) in gate.pending_aux_metrics.items()})

        with patch("torch.distributed.all_reduce", side_effect=lambda value, group: value.mul_(2)) as reduce:
            monitor.sync_aux_loss_metrics()
            monitor.sync_aux_loss_metrics()
            means = monitor.last_mean_aux_losses_by_type
            mean = monitor.last_mean_aux_loss
            calls = [(c.kwargs["group"], c.args[0].numel()) for c in reduce.call_args_list]
            self.assertEqual(calls, [("cp", 4), ("tp", 4), ("dp", 2), ("cp", 2), ("tp", 2)])
        for name, factor in (("aux_loss", 4), ("seq_aux_loss", 4), ("global_aux_loss", 8)):
            expected = torch.stack([row[name] for row in local]) * factor
            torch.testing.assert_close(torch.stack([gate.last_aux_losses[name] for gate in gates]), expected)
            torch.testing.assert_close(means[name], expected.mean())
        torch.testing.assert_close(mean, sum(means.values()))
        self.assertFalse(mean.requires_grad)
        self.assertTrue(all(not gate.pending_aux_metrics for gate in gates))

    def test_route_exclusion_preserves_topk_and_gradients(self) -> None:
        """Feature: Gate and MegaGate exclude routing in both HP checkpoint modes.
        Description: Replay the surrounding block with BF16 activations and all three losses.
        Expectation: Projection and selection execute once. IDs, gradients and counters match eager.
        """
        config = GateConfig(4, 4, 2, scoring_func="sqrtsoftplus")
        settings = SimpleNamespace(
            moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
            moe_aux_loss_coeff=[0.03, 0.05, 0.07], moe_router_bias_update_rate=0.01,
        )
        hidden = torch.randn(2, 3, 4, dtype=torch.bfloat16)

        def _run(gate, reentrant):
            gate.zero_grad(set_to_none=True)
            gate.reset_global_aux_loss_tracker()
            gate.tokens_per_expert.zero_()
            x = hidden.clone().requires_grad_()

            def _block(value):
                return gate(value.sin())

            with aux_loss_scale_context():
                logits, weights, ids = (_block(x) if reentrant is None else
                                        hp_checkpoint(_block, x, use_reentrant=reentrant))
                loss = logits.square().mean() + weights.square().sum()
                bind_aux_loss_scale(loss)
                (loss * 0.25).backward()
            self.assertEqual(gate.ga_steps.item(), 1)
            return (logits.detach(), weights.detach(), ids, x.grad, gate.weight.grad,
                    gate.tokens_per_expert.clone(), gate.global_tokens_per_expert.clone())

        for variant in ("local", "mega"):
            settings.optimized_modules = {"gate": {"implementation": variant}}
            gate = Gate(config=config, context={"module_configs": (settings,)})
            expected = _run(gate, None)
            for mode in (False, True):
                with self.subTest(variant=variant, reentrant=mode), patch.object(
                    router_module, "moe_router", wraps=router_module.moe_router,
                ) as fused, patch.object(
                    router_module, "select_topk_scores", wraps=router_module.select_topk_scores,
                ) as select, patch.object(
                    gate, "_finish_routing", wraps=gate._finish_routing,
                ) as finish:
                    actual = _run(gate, mode)
                    torch.testing.assert_close(actual, expected)
                    finish.assert_called_once()
                    if variant == "local":
                        select.assert_called_once()
                        self.assertEqual(finish.call_args.args[0].dtype, torch.float32)
                    else:
                        fused.assert_called_once()
                        self.assertEqual(fused.call_args.args[0].dtype, hidden.dtype)

    def test_global_counts_excluded_from_recompute(self) -> None:
        """Feature: Checkpoint exclusion for the global count reduction.
        Description: Replay one Gate with a mocked global group and no scale context.
        Expectation: Forward and replay share one count collective and one counter update.
        """
        gate = _router(moe_router_load_balancing_type="global_aux_loss", moe_aux_loss_coeff=0.1)
        gate.dp_groups = (object(),)

        def _route(x: torch.Tensor) -> torch.Tensor:
            return gate(x)[1]

        for reentrant in (False, True):
            with self.subTest(reentrant=reentrant), patch("torch.distributed.all_reduce") as reduce:
                gate.reset_global_aux_loss_tracker()
                x = torch.randn(1, 3, 4, requires_grad=True)
                weights = hp_checkpoint(_route, x, use_reentrant=reentrant)
                (weights.sum() * 0).backward()
                shapes = [tuple(call.args[0].shape) for call in reduce.call_args_list]
                self.assertEqual(shapes, [(4,), ()])
                self.assertIsNone(gate.last_aux_loss)
                MoEMonitorCallback(gate).sync_aux_loss_metrics()
                self.assertEqual(tuple(reduce.call_args.args[0].shape), (1,))
                self.assertIsNotNone(gate.last_aux_loss)
                self.assertEqual(gate.ga_steps.item(), 1)
                self.assertEqual(gate.global_tokens_per_expert.sum().item(), 3)
                self.assertIsNotNone(x.grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_global_aux_loss_zero_then_one_valid_token_microbatches(self) -> None:
        """Feature: Global auxiliary loss after an all-masked microbatch.
        Description: Run microbatch 1 with 0 valid tokens followed by microbatch 2 with 1 valid token.
        Expectation: The empty microbatch contributes to the running average as in Megatron.
        """
        cfg = SimpleNamespace(
            hidden_size=2, num_experts=2, top_k=1, scoring_func="softmax",
            routed_scaling_factor=1.0, normalize_topk=False, sorted_indices=False,
            initializer_range=0.02, moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=1.0,
        )
        gate = Gate(config=cfg)
        with torch.no_grad():
            gate.weight.copy_(torch.eye(2))
        x = torch.tensor([[[1.3862944, 0.0]]])  # softmax -> [0.8, 0.2]
        gate(x, token_mask=torch.tensor([[False]]))
        gate(x, token_mask=torch.tensor([[True]]))
        self.assertEqual(int(gate.ga_steps.item()), 2)
        torch.testing.assert_close(gate.last_aux_loss, torch.tensor(0.8), atol=1e-5, rtol=1e-5)
