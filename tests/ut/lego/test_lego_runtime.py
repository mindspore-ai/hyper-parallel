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
"""Verify schedule invariants and exact gradients without distributed initialization."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.lego.lego_bridge import FeatureBridge
from hyper_parallel.lego.lego_config import LegoConfig
from hyper_parallel.lego.lego_profiler import validate_timeline
from hyper_parallel.lego.lego_runtime import LegoRuntime
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import MODEL_ADAPTER_REGISTRY
from hyper_parallel.trainer.config.resolver import resolve_component


def _inject(batch, features):
    return {**batch, **features}


def _identity(batches, _parents):
    return [{"x": batch["x"]} for batch in batches]


class TestLegoRuntime(unittest.TestCase):
    """Arbitrary stage names, skip connections, independent sizes and dynamic lengths."""

    def test_registry_factory(self):
        """
        Feature: LEGO Model factory
        Description: Register a sensor module and run a staged backward pass.
        Expectation: The registered model receives the exact parameter gradient.
        """
        model = nn.Linear(2, 1, bias=False)
        model.config = SimpleNamespace(model_type="lego_sensor")

        def _bind(module):
            def _encode(group, _inputs):
                return [{"features": module(batch["rows"])} for batch in group]

            return LegoAdapter((LegoStage("sensor", _encode),), _inject)

        spec = ModelAdapterSpec(architecture="SensorModel", model_type="lego_sensor", lego=_bind)
        with patch.dict(MODEL_ADAPTER_REGISTRY, {spec.model_type: spec}):
            runtime = LegoRuntime.from_model(model, LegoConfig("grouped_encoder"))
        batches = [{"rows": torch.tensor([[2., 3.]])}]
        runtime.run_window(batches, lambda _, features: features["sensor"]["features"].sum().backward())
        torch.testing.assert_close(model.weight.grad, batches[0]["rows"])

    def test_shared_output_and_ragged_groups(self):
        """
        Feature: LEGO Ragged features
        Description: Group variable-length inputs and reuse the same output across consumers.
        Expectation: Gradients match direct execution for both schedules and all feature policies.
        """
        torch.manual_seed(10)
        tower = nn.Linear(3, 4).double()
        projection = nn.Linear(4, 2).double()
        batches = [{"x": torch.randn(n, 3, dtype=torch.double)} for n in (2, 0, 3, 1, 4)]

        def _encode(group, _inputs):
            sizes = [len(sample["x"]) for sample in group]
            y = tower(torch.cat([sample["x"] for sample in group]))
            return [{"x": part, "square": part.square()} for part in y.split(sizes)]

        def _project(_group, inputs):
            return [{"z": projection(item["sensor"]["x"] + item["sensor"]["square"])} for item in inputs]

        def _objective(ports):
            return ports["readout"]["z"].sum() + ports["sensor"]["square"].sum() - ports["sensor"]["x"].sum()

        for sample in batches:
            value = tower(sample["x"])
            (projection(value + value.square()).sum() + value.square().sum() - value.sum()).backward()
        params = list(tower.parameters()) + list(projection.parameters())
        expected = [p.grad for p in params]
        adapter = LegoAdapter((LegoStage("readout", _project, ("sensor",)), LegoStage("sensor", _encode)),
                              _inject, ("readout", "sensor"))
        for schedule in ("grouped_encoder", "interleaved_1f1b"):
            for policy in ("keep", "recompute", "cpu_offload"):
                with self.subTest(schedule=schedule, policy=policy):
                    for p in params:
                        p.grad = None
                    config = LegoConfig(schedule, {"sensor": 2, "readout": 3}, True, policy)
                    runtime = LegoRuntime(adapter, config)
                    runtime.run_window(batches, lambda _, features: _objective(features).backward())
                    torch.testing.assert_close([p.grad for p in params], expected)

    def test_freeze_and_unfreeze_between_windows(self):
        """
        Feature: LEGO parameter freezing
        Description: Change trainable modules between windows under both schedules and all storage policies.
        Expectation: Frozen projections pass input gradients and only trainable weights get gradients.
        """
        tower, projection, decoder = [nn.Linear(1, 1, bias=False) for _ in range(3)]
        for module in (tower, projection, decoder):
            nn.init.constant_(module.weight, 2.)
        batches = [{"x": torch.tensor([[value]])} for value in (1., 2.)]

        def encode(group, _inputs):
            return [{"x": tower(batch["x"])} for batch in group]

        def project(_group, inputs):
            return [{"y": projection(features["tower"]["x"])} for features in inputs]

        def decode(_index, features):
            decoder(features["projection"]["y"]).sum().backward()

        adapter = LegoAdapter((LegoStage("tower", encode), LegoStage("projection", project, ("tower",))), _inject)
        for schedule in ("grouped_encoder", "interleaved_1f1b"):
            for policy in ("keep", "cpu_offload", "recompute"):
                runtime = LegoRuntime(adapter, LegoConfig(schedule, {"tower": 2}, feature_policy=policy))
                for trainable in ((False, True, False), (True, False, False), (False, False, True), (True, True, True)):
                    with self.subTest(schedule=schedule, policy=policy, trainable=trainable):
                        modules = (tower, projection, decoder)
                        for module, enabled in zip(modules, trainable):
                            module.zero_grad(set_to_none=True)
                            module.requires_grad_(enabled)
                        runtime.run_window(batches, decode)
                        for module, enabled in zip(modules, trainable):
                            if enabled:
                                self.assertEqual(module.weight.grad.item(), 12.)
                            else:
                                self.assertIsNone(module.weight.grad)

    def test_grouped_order_and_trace(self):
        """
        Feature: LEGO Host timeline
        Description: Record two encoder stages with different group widths.
        Expectation: The trace follows the plan and rejects altered microbatch indices.
        """
        adapter = LegoAdapter((LegoStage("camera", _identity), LegoStage("speech", _identity)), _inject)
        with TemporaryDirectory() as directory:
            config = resolve_component(
                {"schedule": "grouped_encoder", "group_size": {"camera": 2, "speech": 4}, "trace_dir": directory},
                annotation=LegoConfig, path="$.lego",
            )
            runtime = LegoRuntime(adapter, config)
            batches = [{"x": torch.tensor(float(i), requires_grad=True)} for i in range(4)]
            runtime.run_window(batches, lambda i, f: (f["camera"]["x"] + f["speech"]["x"]).backward())
            self.assertEqual([b["x"].grad.item() for b in batches], [2.] * 4)
            trace = json.loads(next(Path(directory).rglob("stage_timeline.json")).read_text())
            observed = trace["observed"]
            self.assertEqual([op["stage"] for op in observed],
                             ["camera", "camera", "speech"] + ["decoder"] * 4 + ["speech", "camera", "camera"])
            self.assertEqual([op["indices"] for op in observed[-3:]], [[0, 1, 2, 3], [0, 1], [2, 3]])
            self.assertEqual(len(observed), len(trace["plan"]["operations"]))
            self.assertEqual(validate_timeline(trace)["microbatches"], 4)
            observed[0]["indices"] = [1, 0]
            with self.assertRaisesRegex(ValueError, "differs from plan"):
                validate_timeline(trace)

    def test_interleaving_and_recovery(self):
        """
        Feature: LEGO Interleaved schedule
        Description: Fail one window and retry with the same runtime.
        Expectation: Each group retires once and evaluation builds no gradient graph.
        """
        adapter = LegoAdapter((LegoStage("camera", _identity),), _inject)
        runtime = LegoRuntime(adapter, LegoConfig("interleaved_1f1b", {"camera": 2}))
        self.assertEqual([op.kind for op in runtime.plan(4).operations],
                         ["forward", "decode", "decode", "backward"] * 2)
        samples = [{"x": torch.tensor(2., requires_grad=True)} for _ in range(2)]
        with self.assertRaisesRegex(RuntimeError, "camera.*x.*decoder"):
            runtime.run_window(samples, lambda i, f: None)
        runtime.run_window(samples, lambda i, f: f["camera"]["x"].backward())
        self.assertTrue(all(b["x"].grad.item() == 1 for b in samples))
        values = runtime.run_window(samples, lambda i, f: f["camera"]["x"], training=False)
        self.assertFalse(any(t.requires_grad for t in values))

    def test_bridge_ownership(self):
        """
        Feature: LEGO Feature ownership
        Description: Exercise empty, frozen, duplicate and malformed ports.
        Expectation: Only valid transitions complete and all gradients are released.
        """
        runtime = LegoRuntime(LegoAdapter((LegoStage("sensor", _identity),), _inject),
                              LegoConfig("grouped_encoder"))
        plan = runtime.plan(1)
        forward, _, backward = plan.operations
        bridge = FeatureBridge(plan, training=True, offload=False)
        data = [{"frozen": torch.ones(1), "empty": torch.empty(0, requires_grad=True)}]
        self.assertEqual(bridge.consume("sensor", 0, ()), {})
        bridge.publish(forward, data)
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            bridge.publish(forward, data)
        with self.assertRaisesRegex(RuntimeError, "Outstanding"):
            bridge.backward(backward)
        leaves = bridge.consume("decoder", 0, ("sensor",))
        self.assertFalse(leaves["sensor"]["frozen"].requires_grad)
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            bridge.consume("decoder", 0, ("sensor",))
        bridge.collect("decoder", 0)
        with self.assertRaisesRegex(RuntimeError, "No outstanding"):
            bridge.collect("decoder", 0)
        bridge.backward(backward)
        bridge.finish()
        self.assertEqual(data[0]["empty"].grad.shape, (0,))
        with self.assertRaisesRegex(TypeError, "port mapping"):
            bridge.publish(forward, [torch.ones(1)])
        with self.assertRaisesRegex(ValueError, "returned"):
            bridge.publish(forward, [])

    def test_invalid_dependencies_and_windows(self):
        """
        Feature: LEGO Schedule validation
        Description: Supply malformed dependencies, counts and model identities.
        Expectation: Invalid configurations fail before any stage runs.
        """
        stage = LegoStage("a", _identity)
        for stages, reason in (
            ((stage, stage), "unique"),
            ((LegoStage("a", _identity, ("missing",)),), "Unknown"),
            ((LegoStage("a", _identity, ("a",)),), "Cycle"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                LegoRuntime(LegoAdapter(stages, _inject), LegoConfig("grouped_encoder")).plan(1)
        adapter = LegoAdapter((stage,), _inject)
        with self.assertRaisesRegex(ValueError, "unreachable"):
            LegoRuntime(LegoAdapter((stage,), _inject, ()), LegoConfig("grouped_encoder")).plan(1)
        with self.assertRaisesRegex(ValueError, "divisible"):
            LegoRuntime(adapter, LegoConfig("grouped_encoder", {"a": 2})).plan(3)
        with self.assertRaisesRegex(ValueError, "Unknown LEGO stages"):
            LegoRuntime(adapter, LegoConfig("grouped_encoder", {"typo": 1})).plan(1)
        with self.assertRaisesRegex(ValueError, "positive"):
            LegoConfig("grouped_encoder", {"a": 0})
        with self.assertRaisesRegex(ValueError, "factory"):
            LegoRuntime.from_model(nn.Linear(1, 1), LegoConfig("grouped_encoder"))
