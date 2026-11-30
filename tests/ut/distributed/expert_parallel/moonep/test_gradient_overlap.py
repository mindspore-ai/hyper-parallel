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
"""Replica dW overlaps NF home GEMMs and follows the complete megakernel."""
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
from threading import RLock
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional

from hyper_parallel.distributed.expert_parallel.moonep.backends.collective import expert_parameter_resources
from hyper_parallel.distributed.expert_parallel.moonep.backends.collective.stage_operations import (
    DenseCollectiveStages,
    DedupCollectiveStages,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.expert_parameter_resources import (
    TransferDomain,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.stage_operations import (
    MegakernelStageOperations,
)


class TestGradientOverlap(unittest.TestCase):
    """Check the real stage math against an independent per-expert autograd graph."""

    def _run(self, fused: bool, dedup: bool, empty_replica: bool, with_fsdp: bool = True) -> None:
        generator = torch.Generator().manual_seed(4096)
        counts = (5, 0) if empty_replica else (2, 3)
        x = torch.randn(5, 3, generator=generator, requires_grad=True)
        gate = torch.randn(2, 3, 4, generator=generator, requires_grad=True)
        down = torch.randn(2, 2, 3, generator=generator, requires_grad=True)
        dy = torch.randn(5, 3, generator=generator)
        outputs, preacts, activations = [], [], []
        begin = 0
        for index, count in enumerate(counts):
            preact = x[begin : begin + count] @ gate[index]
            left, right = preact.chunk(2, dim=-1)
            intermediate = functional.silu(left) * right
            outputs.append(intermediate @ down[index])
            preacts.append(preact.detach())
            activations.append(intermediate.detach())
            begin += count
        (torch.cat(outputs) * dy).sum().backward()
        expected = (x.grad.clone(), gate.grad.clone(), down.grad.clone())
        targets = (torch.zeros(1, 4, 3), torch.zeros(1, 3, 2))
        extension = SimpleNamespace(
            uses_accumulated_grad=lambda _state: fused,
            accumulation_buffers=lambda _state: targets,
            _layouts=lambda _state: ((object(), True), (object(), True)),
        )
        scheduler = SimpleNamespace(hsdp_state=object()) if with_fsdp else None
        executor = SimpleNamespace(
            owner=SimpleNamespace(hsdp_scheduler=scheduler),
            gradient_owner=extension,
            ranks=2,
            gradient_group=object(),
            limit=0.0,
            activation="swiglu",
        )
        resources = SimpleNamespace(gradient_stream=lambda *_: None)
        events, captured = [], {}
        plan = SimpleNamespace(
            home_count=1,
            group_counts=counts,
            boundaries=torch.tensor(counts).cumsum(0),
            any_migration=True,
            sort_order=torch.arange(5),
            send_ids=torch.empty(0, dtype=torch.int64),
            token_transport=SimpleNamespace(pack_backward=lambda dx, _ds: dx.clone()) if dedup else None,
        )
        decoded = SimpleNamespace(
            x=x.detach(),
            preact=torch.cat(preacts),
            intermediate=torch.cat(activations),
            boundaries=plan.boundaries,
        )
        incoming = SimpleNamespace(take=(lambda: (dy.clone(), torch.zeros(5))) if dedup else dy.clone)
        stages = (DedupCollectiveStages if dedup else DenseCollectiveStages)(executor, resources, defaultdict(int))
        packet = object()
        accumulate = expert_parameter_resources.accumulate_grouped_expert_weight_gradients

        def launch(gate_gradient, down_gradient, *_args):
            events.append("G")
            captured["remote"] = gate_gradient.clone(), down_gradient.clone()
            return packet

        def send_dx(payload):
            self.assertNotIn("G", events, f"expected the existing early dX return; actual={events}")
            events.append("dX_return")
            captured["dx"] = (payload if dedup else payload[0]).clone()

        def home_accumulate(*args, **kwargs):
            self.assertIn("G", events, f"expected G before independent home accumulation; actual={events}")
            events.append("home_dW")
            return accumulate(*args, **kwargs)

        def publish(home, remote):
            self.assertIs(remote, packet, f"expected original packet={packet}; actual={remote}")
            events.append("publish")
            captured["home"] = home
            return (None, None) if home is None else home

        with patch.object(expert_parameter_resources, "launch_replica_gradients", side_effect=launch), patch.object(
            expert_parameter_resources, "accumulate_grouped_expert_weight_gradients", side_effect=home_accumulate
        ), patch.object(
            expert_parameter_resources, "wait_home_gradients", return_value=(torch.empty(0, 3, 4), torch.empty(0, 2, 3))
        ):
            result = stages.compute_expert_gradients(
                plan,
                (decoded, None),
                incoming,
                (gate.detach(), down.detach()),
                submit_input_gradients_to_source=send_dx,
                submit_replica_gradient_payload=lambda _payload: None,
                publish_home_gradient_delivery=publish,
            )
        torch.testing.assert_close(captured["dx"], expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][0], expected[1][1:], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(captured["remote"][1], expected[2][1:], rtol=1e-6, atol=1e-6)
        if fused:
            self.assertLess(
                events.index("G"),
                events.index("home_dW"),
                f"expected G submission before home accumulation; actual={events}",
            )
            torch.testing.assert_close(targets[0], expected[1][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(targets[1], expected[2][:1].transpose(1, 2), rtol=1e-6, atol=1e-6)
            self.assertEqual(result, (None, None), f"expected fused gradients=None; actual={result}")
        else:
            torch.testing.assert_close(result[0], expected[1][:1], rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(result[1], expected[2][:1], rtol=1e-6, atol=1e-6)

    def test_fused_dense_and_dedup_launch_before_home_accumulation(self):
        """Feature: NF gradient overlap.
        Description: Preserve early dX return and submit G before home FP32 gradients.
        Expectation: Both stages preserve autograd values and G precedes home work.
        """
        for dedup in (False, True):
            for empty in (False, True):
                with self.subTest(dedup=dedup, empty_replica=empty):
                    self._run(True, dedup, empty)

    def test_private_gradients_preserve_home_and_replica_values(self):
        """Feature: NF private gradient delivery.
        Description: Exercise ordinary home dW with and without an FSDP owner.
        Expectation: Early dX return is preserved and complete home values agree.
        """
        for with_fsdp in (False, True):
            for dedup in (False, True):
                with self.subTest(with_fsdp=with_fsdp, dedup=dedup):
                    self._run(False, dedup, False, with_fsdp)

    def test_g_buffers_record_their_async_stream_before_submission(self):
        """Feature: Replica buffer lifetime.
        Description: Fail submission after the communication stream borrows buffers.
        Expectation: Both buffers are protected before the failing asynchronous call.
        """
        events = []
        compute = object()
        stream = SimpleNamespace(wait_stream=lambda current: events.append(("wait", current)))
        backend = SimpleNamespace(current_stream=lambda: compute, stream=lambda _stream: nullcontext())
        plan = SimpleNamespace(any_migration=True, weight_send=(0, 0), weight_recv=(0, 1))

        def record(tensor, current):
            events.append(("record", current, tensor.shape))

        def fail(*_args, **_kwargs):
            events.append(("submit",))
            raise RuntimeError("submission failed")

        with patch.object(expert_parameter_resources.torch, "npu", backend, create=True), patch.object(
            torch.Tensor, "record_stream", new=record
        ), patch.object(expert_parameter_resources.dist, "all_to_all_single", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                expert_parameter_resources.launch_replica_gradients(
                    torch.ones(1, 3, 4),
                    torch.ones(1, 2, 3),
                    plan,
                    object(),
                    stream,
                )
        self.assertEqual(
            [event[0] for event in events],
            ["wait", "record", "record", "submit"],
            f"expected producer wait and buffer protection before submit; actual={events}",
        )
        self.assertIs(events[0][1], compute, f"expected compute producer={compute}; actual={events[0]}")
        self.assertTrue(
            all(event[1] is stream for event in events[1:3]),
            f"expected both buffers recorded on G stream={stream}; actual={events}",
        )


class TestMegakernelGradientOrdering(unittest.TestCase):
    """Order the full kernel before the existing early-readiness fence and G."""

    def _run(self, migration: bool) -> list:
        events = []
        current = object()
        stream = SimpleNamespace(wait_stream=lambda producer: events.append(("complete_kernel", producer)))
        ready = SimpleNamespace(record=lambda producer: events.append(("ready", producer)))
        backend = SimpleNamespace(
            current_stream=lambda _device: current, stream=lambda _stream: nullcontext(), Event=lambda: ready
        )
        domain = TransferDomain.__new__(TransferDomain)
        domain._lock = RLock()
        domain.poisoned = False
        domain.stream, domain.device = stream, torch.device("cpu")
        domain._exchange = lambda *_args, **_kwargs: events.append(("G",))
        packet = SimpleNamespace(
            owner=domain,
            ready=None,
            finished=False,
            accumulated=False,
            transfer=SimpleNamespace(sent=()) if migration else None,
            gradients=(),
            buffers=(),
            producer=SimpleNamespace(wait_on_stream=lambda _stream: events.append(("producer_fence",))),
        )
        with patch("torch.npu", backend, create=True):
            domain.submit_gradient_payload(packet)
        self.assertIs(packet.ready, ready, f"expected completion event={ready}; actual={packet.ready}")
        if migration:
            self.assertIs(events[0][1], current, f"expected complete C-stream dependency; actual={events}")
        return [event[0] for event in events]

    def test_replica_exchange_follows_complete_kernel(self):
        """Feature: Megakernel gradient ordering.
        Description: Submit a real domain payload with early producer flags available.
        Expectation: The full compute-stream dependency precedes the producer fence and G.
        """
        events = self._run(True)
        self.assertEqual(
            events, ["complete_kernel", "producer_fence", "G", "ready"], f"unexpected submission order: {events}"
        )

    def test_no_migration_records_only_local_completion(self):
        """Feature: Megakernel gradient ordering.
        Description: Submit a payload without any remote readers.
        Expectation: No communication or cross-stream dependency is added.
        """
        events = self._run(False)
        self.assertEqual(events, ["ready"], f"unexpected no-migration work: {events}")

    def test_stage_submits_token_return_before_g_dependency(self):
        """Feature: Megakernel token/gradient stream ordering.
        Description: Publish early dW and token readiness from a joint backward producer.
        Expectation: T is queued before G, so G's complete-kernel fence cannot delay T.
        """
        events = []
        prepared = SimpleNamespace(
            fused=False, output_gradient=torch.zeros(1), compute=object(), returned=object(), gradient=object()
        )

        def run(_work, publish, _dependency, *, submit_return):
            events.append("kernel_queued")
            publish("down", None)
            publish("gate", None)
            self.assertNotIn("G", events, f"G must follow early T submission; actual={events}")
            submit_return()

        def token(payload):
            self.assertIs(payload, prepared.returned)
            events.append("T")

        def gradient(payload):
            self.assertIs(payload, prepared.gradient)
            events.append("G")

        current = SimpleNamespace(wait_event=lambda _ready: events.append("weight_ready"))
        stages = MegakernelStageOperations(object(), object(), {})
        with patch("torch.npu", SimpleNamespace(current_stream=lambda _device: current), create=True):
            scores = stages.compute_expert_gradients(
                SimpleNamespace(compute=SimpleNamespace(run_backward=run)),
                prepared,
                (SimpleNamespace(ready=object()), "scores"),
                (None, None, object()),
                submit_input_gradients_to_source=token,
                submit_replica_gradient_payload=gradient,
                publish_home_gradient_delivery=lambda *_: None,
            )
        self.assertEqual(scores, "scores")
        self.assertEqual(events, ["weight_ready", "kernel_queued", "T", "G"], f"unexpected order: {events}")
