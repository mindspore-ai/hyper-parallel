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
"""CPU contracts for ACLGraph partitioning, replay guards and compiler wiring."""

import copy
import gc
import operator
import unittest
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.immutable_collections import immutable_list
from torch.fx.traceback import preserve_node_meta
from torch.utils._pytree import tree_leaves

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.passes import aclgraph_pass as passes
from hyper_parallel.compile.passes import aclgraph_runtime as runtime
from hyper_parallel.compile.passes import graph_metadata
from hyper_parallel.compile.passes.parallel.fsdp_pass import _free_tensor_storage
from hyper_parallel.compile.passes.pipeline import PassPipeline
from hyper_parallel.distributed.expert_parallel._tracing import expert_parallel_region
from hyper_parallel.models.build_options import CompileConfig
from tests.common.mark_utils import arg_mark


class _Capture:
    """Simulate only native graph recording; Python/FX still execute on CPU."""

    def __init__(self) -> None:
        """Track mock recording boundaries and captured callable state."""
        self.current = None
        self.recordings = []
        self.npu = SimpleNamespace(
            NPUGraph=self._new_graph, graph=self._record, graph_pool_handle=object,
            synchronize=Mock(), get_task_queue_enable=lambda: 1,
        )

    @staticmethod
    def _new_graph():
        return SimpleNamespace(replay=lambda: None)

    @contextmanager
    def _record(self, graph, *, pool):
        del pool
        self.current = graph
        self.recordings.append(graph)
        try:
            yield
        finally:
            self.current = None

    def _run(self, function, inputs):
        """Use captured buffers when replaying an FX region on CPU."""
        saved = function(*inputs)
        if self.current is not None:
            # CPU executes during recording; native NPU recording runs on replay.
            initial = True

            def _replay():
                nonlocal initial
                if initial:
                    initial = False
                    return
                current = function(*inputs)
                for destination, value in zip(tree_leaves(saved), tree_leaves(current), strict=True):
                    if isinstance(destination, torch.Tensor):
                        destination.copy_(value)

            self.current.replay = _replay
        return saved


class _DelayedWork:
    """Model a collective whose output is written only after its host wait."""

    def __init__(self) -> None:
        """Start without an outstanding collective."""
        self.pending = None

    def wait(self) -> bool:
        """Complete the write before downstream tensor consumers execute."""
        self.pending.add_(1)
        self.pending = None
        return True


class TestACLGraphRuntime(unittest.TestCase):
    """Exercise guards and ownership without importing the optional backend."""

    def setUp(self) -> None:
        """Install a CPU simulation of the optional native backend."""
        self.capture = _Capture()
        self.patch = patch.object(runtime, "_get_torch_npu", return_value=SimpleNamespace(npu=self.capture.npu))
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _wrap(self, function, *, static=(), mode="static", output_clone_indices=None,
              coordinator=None, shared_input_keys=None):
        """Construct a wrapper whose captured callable uses CPU replay."""
        if coordinator is None:
            coordinator = runtime._RecaptureCoordinator(coordinate_recapture=mode == "dynamic")
        wrapper = runtime.ACLGraphWrapper(
            function, static_input_indices=static,
            capture_runnable=lambda *args: self.capture._run(function, args),
            recapture_coordinator=coordinator,
            output_clone_indices=output_clone_indices,
            shared_input_keys=shared_input_keys,
        )
        coordinator.wrappers.append(wrapper)
        self.addCleanup(coordinator.teardown)
        self.addCleanup(wrapper.teardown)
        return wrapper

    def test_replay_preserves_state_and_previous_gradients(self):
        """Live state is updated in place; old returned gradients remain valid."""
        state = torch.zeros(())

        def _step(value, accumulator):
            accumulator.add_(value.sum())
            return {"state": accumulator, "gradient": value * 2}

        wrapper = self._wrap(_step, static=(1,))
        retained = []
        with patch.object(wrapper.recapture_coordinator, "_coordinate") as coordinate:
            for index in range(1, 5):
                result = wrapper(torch.full((4,), float(index)), state)
                self.assertIs(result["state"], state)
                retained.append((result["gradient"], torch.full((4,), float(2 * index))))
                for actual, expected in retained:
                    torch.testing.assert_close(actual, expected)
                self.assertEqual(state.item(), 4 * index * (index + 1) / 2)
            coordinate.assert_not_called()
        self.assertEqual(len(self.capture.recordings), 1)
        wrapper.teardown()
        self.assertIsNone(wrapper.graph)
        self.assertIsNone(wrapper.args)

    def test_signature_changes_are_rejected_before_replay(self):
        """Shape, stride, dtype, scalar type/value and static address are guards."""
        cases = (
            (torch.ones(3, 2), 1, "shape"),
            (torch.ones(2, 2).t(), 1, "stride"),
            (torch.ones(2, 2, dtype=torch.float64), 1, "dtype"),
            (torch.ones(2, 2), 2, "scalar"),
            (torch.ones(2, 2), True, "scalar"),
        )
        for value, scale, reason in cases:
            with self.subTest(reason=reason, scale=scale):
                wrapper = self._wrap(lambda x, multiplier: x * multiplier)
                wrapper(torch.ones(2, 2), 1)
                wrapper(torch.ones(2, 2), 1)
                with self.assertRaisesRegex(ValueError, reason):
                    wrapper(value, scale)
        wrapper = self._wrap(lambda x: x + 1, static=(0,))
        value = torch.ones(2)
        wrapper(value)
        wrapper(value)
        with self.assertRaisesRegex(ValueError, "static address"):
            wrapper(value.clone())

    def test_static_replay_coordinates_local_and_peer_rejection(self):
        """Any rank's signature mismatch rejects every rank before native replay."""
        wrapper = self._wrap(lambda value: value * 3, static=(0,))
        value = torch.ones(2)
        wrapper(value)
        wrapper(value)
        coordinator = wrapper.recapture_coordinator
        coordinator.group = object()
        self.addCleanup(setattr, coordinator, "group", None)
        with patch.object(runtime.torch.distributed, "all_reduce") as reduce, \
                patch.object(wrapper.graph, "replay") as replay:
            for changed, peer, reason in ((False, True, "peer signature mismatch"), (True, False, "static address"),
                                          (False, False, None)):
                with self.subTest(local_change=changed, peer_change=peer):
                    reduce.reset_mock()
                    replay.reset_mock()
                    reduce.side_effect = (
                        lambda flags, peer=peer, **_kwargs: flags.__setitem__(0, 1) if peer else None
                    )
                    if reason is None:
                        torch.testing.assert_close(wrapper(value), value * 3)
                        replay.assert_called_once_with()
                    else:
                        with self.assertRaisesRegex(ValueError, reason):
                            wrapper(value.clone() if changed else value)
                        replay.assert_not_called()
                    reduce.assert_called_once()
                    flags = reduce.call_args.args[0]
                    self.assertEqual((flags.device.type, flags.dtype), ("cpu", torch.int32))
                    self.assertIs(reduce.call_args.kwargs["group"], coordinator.group)
                    self.assertEqual(reduce.call_args.kwargs["op"], torch.distributed.ReduceOp.MAX)
        self.assertEqual(len(self.capture.recordings), 1)

    def test_dynamic_mode_recaptures_changed_layout_and_state(self):
        """Shared staging follows recording generations, then releases with graphs."""
        wrapper = self._wrap(lambda value, state: value + state, static=(1,), mode="dynamic",
                             shared_input_keys={0: "producer"})
        coordinator = wrapper.recapture_coordinator
        other = self._wrap(lambda value, state: value * state, static=(1,), mode="dynamic",
                           coordinator=coordinator, shared_input_keys={0: "producer"})
        state = torch.tensor(1.0)
        previous_size, previous_pointer = 0, 0
        for size in (2, 2, 2, 4, 4, 4):
            value = torch.full((size,), float(size))
            torch.testing.assert_close(wrapper(value, state), value + 1)
            torch.testing.assert_close(other(value, state), value)
            if wrapper.args is not None:
                self.assertEqual(wrapper.args[0].data_ptr(), other.args[0].data_ptr())
                if previous_size and previous_size != size:
                    self.assertNotEqual(wrapper.args[0].data_ptr(), previous_pointer)
                previous_size, previous_pointer = size, wrapper.args[0].data_ptr()
        self.assertEqual(len(self.capture.recordings), 4)
        prior_pointer = wrapper.args[0].data_ptr()
        other_state = state
        state = state.clone()
        torch.testing.assert_close(wrapper(torch.ones(4), state), torch.full((4,), 2.0))
        torch.testing.assert_close(other(torch.ones(4), other_state), torch.ones(4))
        self.assertEqual(len(self.capture.recordings), 5)
        self.assertNotEqual(wrapper.pool_id, other.pool_id)
        self.assertNotEqual(wrapper.args[0].data_ptr(), other.args[0].data_ptr())
        for _ in range(2):
            torch.testing.assert_close(wrapper(torch.ones(4), state), torch.full((4,), 2.0))
            torch.testing.assert_close(other(torch.ones(4), other_state), torch.ones(4))
        self.assertEqual(len(self.capture.recordings), 7)
        self.assertEqual(wrapper.pool_id, other.pool_id)
        self.assertNotEqual(wrapper.args[0].data_ptr(), prior_pointer)
        self.assertEqual(wrapper.args[0].data_ptr(), other.args[0].data_ptr())
        saved = weakref.ref(wrapper.args[0])
        wrapper.teardown()
        other.teardown()
        coordinator.teardown()
        self.capture.recordings.clear()
        gc.collect()
        self.assertIsNone(saved())

    def test_interpreter_releases_completed_and_failed_environments(self) -> None:
        """Caller-owned gradients survive; completed and exceptional roots do not."""
        module = make_fx(lambda value: (value.sum(), value * 2))(torch.ones(3))
        interpreter = runtime._PartitionInterpreter(module)
        result = interpreter.run(torch.tensor([1., 2., 3.]))
        torch.testing.assert_close(result[0], torch.tensor(6.))
        torch.testing.assert_close(result[1], torch.tensor([2., 4., 6.]))
        self.assertEqual(interpreter.env, {})
        gradient = weakref.ref(result[1])
        consumed = result[1].clone()
        del result
        gc.collect()
        self.assertIsNone(gradient())
        torch.testing.assert_close(consumed, torch.tensor([2., 4., 6.]))

        placeholder = next(iter(module.graph.find_nodes(op="placeholder")))
        sentinel = object()
        initial_env = {placeholder: torch.ones(3), sentinel: "external owner"}
        result = interpreter.run(initial_env=initial_env)
        torch.testing.assert_close(result[1], torch.full((3,), 2.))
        self.assertEqual(initial_env[sentinel], "external owner")
        self.assertEqual(interpreter.env, {})

        error = RuntimeError("host failure")
        graph = torch.fx.Graph()
        value = graph.placeholder("value")

        def _fail(tensor):
            del tensor
            raise error

        failed = graph.call_function(_fail, (value,))
        graph.output(failed)
        interpreter = runtime._PartitionInterpreter(torch.fx.GraphModule({}, graph))
        with self.assertRaisesRegex(RuntimeError, "host failure") as raised:
            interpreter.run(torch.ones(3))
        self.assertIs(raised.exception, error)
        self.assertEqual(interpreter.env, {})

    def test_remote_input_change_coordinates_recapture(self):
        """All ranks enter recording even when only another rank changes input."""
        wrapper = self._wrap(lambda value: value * 3, mode="dynamic")
        coordinator = wrapper.recapture_coordinator
        coordinator.initialized = True
        coordinator.group = object()
        # Clear the simulated group before coordinator cleanup, including assertion failures.
        self.addCleanup(setattr, coordinator, "group", None)
        with patch.object(runtime.torch.distributed, "all_reduce") as reduce:
            wrapper(torch.ones(2))
            wrapper(torch.ones(2))
            first_graph = wrapper.graph
            reduce.side_effect = lambda flags, **kwargs: flags.__setitem__(0, 1)
            wrapper(torch.ones(2))
            self.assertIsNot(wrapper.graph, first_graph)
            self.assertEqual(len(self.capture.recordings), 2)
            reduce.side_effect = None
            wrapper(torch.ones(2))
            self.assertEqual(len(self.capture.recordings), 2)


class TestACLGraphPass(unittest.TestCase):
    """Run the actual partition pass and FX interpreter against CPU tensors."""

    def setUp(self) -> None:
        """Install a CPU simulation of the optional native backend."""
        self.capture = _Capture()
        self.addCleanup(patch.stopall)
        patch.object(runtime, "_get_torch_npu", return_value=SimpleNamespace(npu=self.capture.npu)).start()
        patch.object(passes, "prepare_aclgraph_runtime").start()
        # CUDA FakeTensors are available in CPU PyTorch builds, including those
        # with no registered private NPU backend. Only metadata uses this label.
        patch.object(passes, "_is_npu_tensor", side_effect=lambda value: value.device.type == "cuda").start()
        original = torch.fx.Interpreter.boxed_run

        def _boxed_run(interpreter, args):
            values = list(args)
            return self.capture._run(lambda *inputs: original(interpreter, list(inputs)), values)

        patch.object(torch.fx.Interpreter, "boxed_run", _boxed_run).start()

    @staticmethod
    def _graph():
        """Create device work separated by an explicit CPU scalar read."""
        mode = FakeTensorMode()
        def _fake(shape):
            return FakeTensor(mode, torch.empty(shape, device="meta"), torch.device("cuda:0"))
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        state = graph.placeholder("state")
        value.meta["val"] = _fake((2, 2))
        state.meta["val"] = _fake((2, 2))
        product = graph.call_function(torch.ops.aten.mm.default, (value, state))
        product.meta["val"] = _fake((2, 2))
        total = graph.call_function(torch.ops.aten.sum.default, (product,))
        total.meta["val"] = _fake(())
        host = graph.call_function(torch.ops.aten._to_copy.default, (total,), {"device": torch.device("cpu")})
        host.meta["val"] = torch.empty(())
        scalar = graph.call_function(torch.ops.aten._local_scalar_dense.default, (host,))
        scalar.meta["val"] = 1.0
        result = graph.call_function(torch.ops.aten.mul.Scalar, (product, scalar))
        result.meta["val"] = _fake((2, 2))
        graph.output(result)
        module = torch.fx.GraphModule({}, graph)
        module.loss_dict_keys = ["loss"]
        return module

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_host_partition_replay_and_escaping_outputs(self):
        """
        Feature: ACLGraph partition replay and FSDP metadata preservation.
        Description: Replay changing inputs across host partitions and retain prior outputs and padding metadata.
        Expectation: Outputs remain valid and the replacement graph preserves physical FSDP layout metadata.
        """
        source = self._graph()
        source.fsdp_sharded_param_names = frozenset({"weight"})
        expected_padding = {"weight": (3, 4)}
        source.fsdp_padded_params = expected_padding
        gm = passes.ACLGraphPass().run(source, PassConfig(aclgraph_mode="static"), static_input_indices=(1,))
        self.addCleanup(runtime.teardown_aclgraph, gm)
        self.assertEqual([entry["host"] for entry in gm.meta["aclgraph_partitions"]], [False, True, False])
        self.assertEqual(gm.loss_dict_keys, ["loss"])
        self.assertEqual(gm.fsdp_sharded_param_names, {"weight"})
        actual_padding = getattr(gm, "fsdp_padded_params", None)
        self.assertEqual(
            actual_padding, expected_padding,
            f"Expected padding metadata={expected_padding}, got={actual_padding}",
        )
        state = torch.eye(2)
        retained = []
        for data in ([[1., 2.], [3., 4.]], [[4., 3.], [2., 1.]], [[3., 1.], [2., 4.]]):
            source = torch.tensor(data)
            actual = gm(source, state)
            retained.append((actual, source * source.sum()))
            for output, expected in retained:
                torch.testing.assert_close(output, expected)
        self.assertEqual(len(self.capture.recordings), 2)
        runtime.teardown_aclgraph(gm)
        self.assertTrue(all(wrapper.graph is None for wrapper in gm._aclgraph_wrappers))

    @arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_private_staging_reuses_different_eager_producers_after_free(self) -> None:
        """A later free of the original producer must not pin each private staging allocation."""
        produced_references = []

        def _produce(value, scale):
            result = value * scale
            produced_references.append(weakref.ref(result))
            return result

        template = next(iter(self._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        value.meta["val"] = template
        outputs = []
        for scale in (2, 3):
            produced = graph.call_function(_produce, (value, scale))
            produced.meta["val"] = template.clone()
            result = graph.call_function(torch.ops.aten.square.default, (produced,))
            result.meta["val"] = template.clone()
            freed = graph.call_function(_free_tensor_storage, (produced,))
            freed.meta.update(val=None, comm_type="fsdp_reshard_free")
            outputs.append(result)
        graph.output(tuple(outputs))
        module = passes._partition_graph(
            torch.fx.GraphModule({}, graph), static_input_indices=set(), coordinate_recapture=False,
        )
        self.addCleanup(runtime.teardown_aclgraph, module)
        retained = []
        for number in (1., 2., 3., 4.):
            actual = module(torch.full((2, 2), number))
            expected = tuple(torch.full((2, 2), (number * scale) ** 2) for scale in (2, 3))
            retained.append((actual, expected))
            gc.collect()
            live = sum(reference() is not None for reference in produced_references)
            self.assertEqual(live, 0, f"Expected released original producers, got {live} live tensors")
            for prior, reference in retained:
                torch.testing.assert_close(prior, reference, rtol=0, atol=0,
                                           msg=f"Expected retained {reference}, got {prior}")
        buffers = [wrapper.args[0] for wrapper in module._aclgraph_wrappers]
        self.assertEqual(len(buffers), 2, f"Expected two capture consumers, got {len(buffers)}")
        self.assertEqual(buffers[0].data_ptr(), buffers[1].data_ptr(),
                         f"Expected one private slot, got {[value.data_ptr() for value in buffers]}")

    @arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_scratch_inputs_keep_simultaneous_arguments_and_output_aliases_distinct(self) -> None:
        """Two simultaneous values cannot overwrite one slot, and returned views cannot borrow it."""
        template = next(iter(self._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        left, right = graph.placeholder("left"), graph.placeholder("right")
        left.meta["val"], right.meta["val"] = template.clone(), template.clone()
        result = graph.call_function(torch.ops.aten.add.Tensor, (left, right))
        result.meta["val"] = template.clone()
        output = graph.output(result)
        module = torch.fx.GraphModule({}, graph)
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertNotEqual(keys[0], keys[1], f"Expected distinct simultaneous slots, got {keys}")
        right.meta["val"] = FakeTensor(
            template.fake_mode, torch.empty_strided((2, 2), (1, 0), device="meta"), template.device,
        )
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertNotEqual(keys[0], keys[1], f"Meta-layout convergence must not merge actual input slots: {keys}")
        coordinator = runtime._RecaptureCoordinator(coordinate_recapture=False)
        def function(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
            """Add independent capture inputs."""
            return first + second

        wrapper = runtime.ACLGraphWrapper(
            function, static_input_indices=(), shared_input_keys=keys, recapture_coordinator=coordinator,
            capture_runnable=lambda *args: self.capture._run(function, args),
        )
        coordinator.wrappers.append(wrapper)
        self.addCleanup(coordinator.teardown)
        self.addCleanup(wrapper.teardown)
        for number in (1., 2., 3.):
            actual = wrapper(torch.full((2, 2), number), torch.full((2, 2), 10 * number))
            expected = torch.full((2, 2), 11 * number)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0,
                                       msg=f"Expected independent actual layouts {expected}, got {actual}")
        self.assertNotEqual(wrapper.args[0].data_ptr(), wrapper.args[1].data_ptr(),
                            f"Expected different saved buffers, got {wrapper.args}")
        with graph.inserting_before(output):
            alias = graph.call_function(torch.ops.aten.view.default, (left, (4,)))
            alias.meta["val"] = left.meta["val"].view(4)
        output.args = (alias,)
        module.recompile()
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertNotIn(0, keys, f"Returned input alias must retain private ownership, got {keys}")

    @arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_scratch_async_reads_require_join_and_storage_rebinding_falls_back(self) -> None:
        """Collective reads must finish before scratch overwrite; external storage cannot retain slots."""
        template = next(iter(self._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        value.meta["val"] = template
        collective = graph.call_function(torch.ops._c10d_functional.all_gather_into_tensor.default,
                                         (value, 2, "cpu-test-group"))
        collective.meta["val"] = template.clone()
        total = graph.call_function(torch.ops.aten.sum.default, (collective,))
        total.meta["val"] = template.sum()
        output = graph.output(total)
        module = torch.fx.GraphModule({}, graph)
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertNotIn(0, keys, f"Unjoined asynchronous input read must not reuse scratch, got {keys}")
        with graph.inserting_before(total):
            joined = graph.call_function(torch.ops._c10d_functional.wait_tensor.default, (collective,))
            joined.meta["val"] = collective.meta["val"]
        module.recompile()
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertIn(0, keys, f"Explicitly joined private input should reuse scratch, got {keys}")
        with graph.inserting_before(output):
            external = graph.call_function(torch.ops.aten.empty_like.default, (value,))
            external.meta["val"] = template.clone()
            rebound = graph.call_function(torch.ops.aten.set_.source_Tensor, (external, value))
            rebound.meta["val"] = template
        module.recompile()
        keys = passes._scratch_input_keys(module, set(), set())
        self.assertNotIn(0, keys, f"Storage rebinding into external state must retain ownership, got {keys}")

    def test_accumulation_capture_bounds_static_tensor_sizes(self):
        """Keep oversized tensors and their direct consumers outside a native capture."""
        graph = torch.fx.Graph()
        source = graph.placeholder("source")
        large = graph.call_function(torch.neg, (source,))
        reduced = graph.call_function(torch.sum, (large,))
        small = graph.call_function(torch.neg, (reduced,))
        graph.output(small)
        large.meta["val"] = (torch.empty(1024, 1024, device="meta"),)
        reduced.meta["val"] = torch.empty((), device="meta")
        module = torch.fx.GraphModule(torch.nn.Module(), graph)
        passes._mark_large_tensor_boundaries(module, 4)
        self.assertFalse(large.meta.get("aclgraph_eager"))
        passes._mark_large_tensor_boundaries(module, 1)
        self.assertTrue(large.meta["aclgraph_eager"])
        self.assertTrue(reduced.meta["aclgraph_eager"])
        self.assertFalse(small.meta.get("aclgraph_eager"))

    def test_capture_budget_prefers_larger_regions(self):
        """A later larger region wins over an earlier smaller candidate."""
        source = self._graph()
        output = next(node for node in source.graph.nodes if node.op == "output")
        result = output.args[0]
        with source.graph.inserting_before(output):
            positive = source.graph.call_function(torch.ops.aten.relu.default, (result,))
            positive.meta["val"] = result.meta["val"].clone()
            squared = source.graph.call_function(torch.ops.aten.square.default, (positive,))
            squared.meta["val"] = result.meta["val"].clone()
        output.args = (squared,)
        source.recompile()
        gm = passes.ACLGraphPass().run(
            source, PassConfig(aclgraph_mode="static", aclgraph_max_capture_regions=1), static_input_indices=(1,),
        )
        self.addCleanup(runtime.teardown_aclgraph, gm)
        self.assertEqual([entry["host"] for entry in gm.meta["aclgraph_partitions"]], [True, False])
        state = torch.eye(2)
        for values in ([[1., 2.], [3., 4.]], [[4., 3.], [2., 1.]], [[3., 1.], [2., 4.]]):
            value = torch.tensor(values)
            torch.testing.assert_close(gm(value, state), (value * value.sum()).relu().square())
        self.assertEqual(len(self.capture.recordings), 1)

    def test_minimum_capture_nodes_keeps_inclusive_boundary(self):
        """Keep complete regions at the minimum and preserve eager-only fallback."""
        for minimum, captures, dropped in ((0, 2, 0), (2, 1, 1), (3, 0, 2)):
            with self.subTest(minimum=minimum):
                gm = passes.ACLGraphPass().run(
                    self._graph(), PassConfig(aclgraph_mode="static", aclgraph_min_capture_nodes=minimum),
                    static_input_indices=(1,),
                )
                self.addCleanup(runtime.teardown_aclgraph, gm)
                stats = gm.meta["aclgraph_partition_stats"]
                self.assertEqual(stats["capture_regions"], captures)
                self.assertEqual(stats["min_nodes_dropped_device_regions"], dropped)
                self.assertEqual(stats["budget_dropped_device_regions"], 0)
                recordings = len(self.capture.recordings)
                state = torch.eye(2)
                retained = []
                for index in range(4):
                    value = torch.arange(4.).roll(index).reshape(2, 2)
                    retained.append((gm(value, state), value * value.sum()))
                    for actual, expected in retained:
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(len(self.capture.recordings) - recordings, captures)

    @staticmethod
    def _collective_region_graph():
        """Feed eager communication and its output alias into captured compute."""
        template = next(iter(TestACLGraphPass._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        value.meta["val"] = template
        source = graph.call_function(torch.ops.aten.alias.default, (value,))
        source.meta.update(val=template, custom={"expert_parallel": True})
        gathered = graph.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default, (source, 2, "unused"),
        )
        gathered.meta["val"] = template.repeat(2, 1)
        waited = graph.call_function(torch.ops._c10d_functional.wait_tensor.default, (gathered,))
        waited.meta["val"] = gathered.meta["val"]
        viewed = graph.call_function(torch.ops.aten.view.default, (waited, (4, 2)))
        viewed.meta["val"] = waited.meta["val"].view(4, 2)
        output = graph.call_function(torch.ops.aten.alias.default, (viewed,))
        output.meta.update(val=viewed.meta["val"], custom={"expert_parallel": True})
        result = graph.call_function(torch.ops.aten.square.default, (output,))
        result.meta["val"] = output.meta["val"].clone()
        graph.output((output, result))
        return torch.fx.GraphModule({}, graph)

    def test_eager_collective_alias_feeds_replay_without_stale_buffers(self) -> None:
        """Feature: Eager communication output ownership across replay.

        Description: Feed fresh AG/view output to downstream capture over changing inputs.
        Expectation: Results update and retained aliases survive without borrowed buffers.
        """
        source = self._collective_region_graph()
        gm = passes._partition_graph(source, static_input_indices=set(), coordinate_recapture=False)
        self.addCleanup(runtime.teardown_aclgraph, gm)
        self.assertEqual(len(gm._aclgraph_wrappers), 1)
        wrapper = gm._aclgraph_wrappers[0]
        self.assertEqual(wrapper.static_input_indices, set())
        self.assertEqual(wrapper.borrowed_input_indices, set())
        retained = []
        with patch.object(torch.ops._c10d_functional.all_gather_into_tensor, "default",
                          side_effect=lambda value, degree, group: value.repeat(degree, 1)), \
                patch.object(torch.ops._c10d_functional.wait_tensor, "default", side_effect=lambda value: value):
            for index in range(4):
                value = torch.arange(4.).reshape(2, 2) + index
                expected = value.repeat(2, 1)
                retained.append((gm(value), (expected, expected.square())))
                for actual, reference in retained:
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertEqual(len(self.capture.recordings), 1)

    @staticmethod
    def _view_only_graph(work):
        """Build views of a pending collective followed by its host wait."""
        template = next(iter(TestACLGraphPass._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        value.meta["val"] = template
        group = graph.placeholder("group")
        reduction = graph.placeholder("reduction")
        raw = graph.call_function(torch.ops.c10d.allreduce_.default, ([value], group, reduction, None))
        raw.meta["val"] = ([template], object())
        start = graph.call_function(operator.getitem, (raw, 0))
        start.meta["val"] = [template]
        selected = graph.call_function(operator.getitem, (start, 0))
        selected.meta["val"] = template
        first = graph.call_function(torch.ops.aten.view.default, (selected, (4,)))
        first.meta["val"] = template.view(4)
        second = graph.call_function(torch.ops.aten.view.default, (first, (2, 2)))
        second.meta["val"] = template
        pending = graph.get_attr("pending_work")
        pending.meta["val"] = work
        waited = graph.call_method("wait", (pending,))
        waited.meta["val"] = True
        end = graph.call_function(torch.ops.aten.alias.default, (second,))
        end.meta.update(val=template, custom={"expert_parallel": True})
        squared = graph.call_function(torch.ops.aten.square.default, (end,))
        squared.meta["val"] = template.clone()
        graph.output((end, squared))
        root = torch.nn.Module()
        root.pending_work = work
        return torch.fx.GraphModule(root, graph)

    def test_views_preserve_delayed_collective_results_until_host_wait(self) -> None:
        """Feature: Views of pending collective results.

        Description: Complete a raw collective only at the host wait after its views.
        Expectation: Capture and replay consume the completed result after the wait.
        """
        work = _DelayedWork()
        source = self._view_only_graph(work)
        gm = passes._partition_graph(source, static_input_indices=set(), coordinate_recapture=False)
        self.addCleanup(runtime.teardown_aclgraph, gm)
        self.assertEqual(source.meta["aclgraph_partition_stats"]["view_only_eager_regions"], 1)

        def begin(values: list[torch.Tensor], *_unused: object) -> tuple[list[torch.Tensor], _DelayedWork]:
            """Defer the collective's result until the explicit host wait."""
            work.pending = values[0]
            return values, work

        with patch.object(torch.ops.c10d.allreduce_, "default", side_effect=begin):
            for step in range(4):
                value = torch.arange(4.).reshape(2, 2) + step
                expected = (value + 1).square()
                _, actual = gm(value, object(), object())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @staticmethod
    def _storage_free_graph(case="internal"):
        """Build owned releases and representative unsafe storage lifetimes."""
        template = next(iter(TestACLGraphPass._graph().graph.nodes)).meta["val"]
        graph = torch.fx.Graph()
        value = graph.placeholder("value")
        value.meta["val"] = template
        state = None
        if case == "external_add":
            state = graph.placeholder("state")
            state.meta["val"] = template.clone()
        target = graph.call_function(torch.ops.aten.clone.default, (value,))
        target.meta["val"] = template.clone()
        if case == "external_input":
            target = value
        if case in ("internal_all_gather", "external_wait"):
            degree = 2 if case == "internal_all_gather" else 1
            target.target = torch.ops._c10d_functional.all_gather_into_tensor.default
            target.args = (value, degree, "unused")
            target.meta["val"] = template.repeat(degree, 1)
            if case == "external_wait":
                barrier = graph.call_function(float, (1,))
                barrier.meta["val"] = 1.0
            waited = graph.call_function(torch.ops._c10d_functional.wait_tensor.default, (target,))
            waited.meta["val"] = target.meta["val"].clone()
            target = waited
        read_target = target
        if case == "immutable_list":
            parts = graph.call_function(torch.ops.aten.split_with_sizes.default, (target, [1, 1], 0))
            parts.meta["val"] = immutable_list(target.meta["val"].split((1, 1), dim=0))
            read_target = graph.call_function(operator.getitem, (parts, 0))
            read_target.meta["val"] = parts.meta["val"][0]
        computed = graph.call_function(torch.ops.aten.sin.default, (read_target,))
        computed.meta["val"] = read_target.meta["val"].clone()
        if state is not None:
            added = graph.call_function(torch.ops.aten.add_.Tensor, (state, computed))
            added.meta["val"] = state.meta["val"]
        if case == "missing_metadata":
            del computed.meta["val"]
        if case == "storage_rebind":
            rebound = graph.call_function(torch.ops.aten.set_.source_Tensor, (value, target))
            rebound.meta["val"] = template
        if case == "fixed_point":
            bad_free = graph.call_function(_free_tensor_storage, (value,))
            bad_free.meta["comm_type"] = "fsdp_reshard_free"
        released = graph.call_function(_free_tensor_storage, (target,))
        released.meta["comm_type"] = "unrecognized_free" if case == "wrong_tag" else "fsdp_reshard_free_backward"
        result = graph.call_function(torch.ops.aten.mul.Scalar, (target if case == "later_alias_read" else computed, 2))
        result.meta["val"] = read_target.meta["val"].clone()
        graph.output((result, target) if case == "escaping_output" else result)
        return torch.fx.GraphModule({}, graph), released

    def test_private_storage_free_stays_inside_one_capture_across_replays(self) -> None:
        """A private clone is released after its last read without splitting the region."""
        for case in ("internal", "immutable_list", "external_add"):
            with self.subTest(case=case):
                source, released = self._storage_free_graph(case)
                for node in source.graph.nodes:
                    if isinstance(node.meta.get("val"), immutable_list):
                        self.assertTrue(graph_metadata.tensor_storages(node))
                recordings = len(self.capture.recordings)
                gm = passes._partition_graph(source, static_input_indices=set(), coordinate_recapture=False)
                self.addCleanup(runtime.teardown_aclgraph, gm)
                stats = gm.meta["aclgraph_partition_stats"]
                self.assertEqual((stats["strict_device_regions"], stats["device_regions_after_free_admission"]), (2, 1))
                self.assertEqual(stats["admitted_helper_names"], [released.name])
                self.assertEqual(len(gm._aclgraph_wrappers), 1)
                state = torch.zeros(2, 2)
                state_expected = state.clone()
                retained = []
                for index in range(4):
                    value = torch.arange(4.).reshape(2, 2) + index
                    inputs = (value,)
                    if case == "external_add":
                        inputs = (*inputs, state)
                    expected = (value[:1] if case == "immutable_list" else value).sin() * 2
                    retained.append((gm(*inputs), expected))
                    for actual, expected in retained:
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    if case == "external_add":
                        state_expected = state_expected + value.sin()
                    torch.testing.assert_close(state, state_expected, rtol=0, atol=0)
                self.assertEqual(len(self.capture.recordings), recordings + 1)

    def test_internal_all_gather_free_accepts_absent_none_result_metadata(self) -> None:
        """Functional AG owns wait/view storage even when FakeTensorProp omits free val."""
        source, released = self._storage_free_graph("internal_all_gather")
        self.assertNotIn("val", released.meta)
        partitions, hosts = passes._partitions(source)
        self.assertNotIn(partitions[released], hosts)
        self.assertEqual(source.meta["aclgraph_partition_stats"]["storage_free_admitted"], 1)
        self.assertEqual(source.meta["aclgraph_partition_stats"]["device_regions_after_free_admission"], 1)

    def test_storage_free_rejects_external_escaping_and_unproven_aliases(self) -> None:
        """Frees cannot borrow external storage or hide wait aliases behind fake allocations."""
        for case in ("external_input", "escaping_output", "missing_metadata", "external_wait",
                     "later_alias_read", "storage_rebind", "wrong_tag"):
            with self.subTest(case=case):
                source, released = self._storage_free_graph(case)
                partitions, hosts = passes._partitions(source)
                self.assertIn(partitions[released], hosts)
                stats = source.meta["aclgraph_partition_stats"]
                self.assertEqual(stats["admitted_helper_names"], [])
                self.assertEqual(stats["rejected_helper_names"], [] if case == "wrong_tag" else [released.name])
                if case == "missing_metadata":
                    self.assertGreater(stats["missing_metadata_node_count"], 0)
                    self.assertIn("aten.sin.default", stats["missing_metadata_target_counts"])

    def test_failed_storage_free_repartitions_until_ownership_is_stable(self) -> None:
        """Rejecting one helper must invalidate another whose allocation moved outside."""
        source, released = self._storage_free_graph("fixed_point")
        partitions, hosts = passes._partitions(source, max_capture_regions=1)
        stats = source.meta["aclgraph_partition_stats"]
        self.assertEqual(stats["storage_free_candidates"], 2)
        self.assertEqual(stats["storage_free_admitted"], 0)
        self.assertEqual(stats["storage_free_rejected"], 2)
        self.assertGreaterEqual(stats["fixed_point_iterations"], 2)
        self.assertIn(partitions[released], hosts)

    def test_dynamic_routed_forward_and_backward_replay(self):
        """Changing routed row counts must preserve loss and gradient across replay."""
        @expert_parallel_region()
        def _experts(value):
            return value.masked_select(value > 0).square().sum()

        def _joint(value):
            loss = _experts(value * 2).square()
            return loss, torch.autograd.grad(loss, value)[0]

        with preserve_node_meta():
            source = make_fx(_joint, tracing_mode="symbolic")(torch.tensor([1., -1., 2., -2.], requires_grad=True))
        mode = FakeTensorMode()
        for node in source.graph.nodes:
            if isinstance(value := node.meta.get("val"), torch.Tensor):
                node.meta["val"] = FakeTensor(mode, torch.empty_like(value, device="meta"), torch.device("cuda"))
        gm = passes._partition_graph(source, static_input_indices=set(), coordinate_recapture=False)
        self.addCleanup(runtime.teardown_aclgraph, gm)
        self.assertTrue(gm._aclgraph_wrappers)
        for region in gm.children():
            if hasattr(region, "_aclgraph_wrapper"):
                self.assertFalse(any(node.meta.get("custom", {}).get("expert_parallel")
                                     for node in region.graph.nodes if node.op != "placeholder"))
        retained = []
        for values in ([1., -1., 2., -2.], [1., 2., 3., 4.], [-1., -2., 3., -4.],
                       [-1., -2., -3., -4.], [2., 1., -1., 3.]):
            positive_square_sum = sum(value * value for value in values if value > 0)
            expected = (torch.tensor(16.0 * positive_square_sum ** 2), torch.tensor([
                64 * positive_square_sum * value if value > 0 else 0. for value in values
            ]))
            retained.append((gm(torch.tensor(values)), expected))
            for actual, reference in retained:
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertEqual(len(self.capture.recordings), len(gm._aclgraph_wrappers))

    def test_metadata_uses_live_shards_instead_of_full_trace_examples(self):
        """Post-FSDP propagation must size collectives from physical shards."""
        model = torch.nn.Linear(4, 4, bias=False)
        gm = make_fx(lambda weight, value: value.mm(weight.t()), tracing_mode="fake")(
            torch.ones(4, 4), torch.ones(3, 4)
        )
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        examples = tuple(node.meta["val"] for node in placeholders)
        gm.state_fqns = ["weight"]
        weight = placeholders[0]
        users = list(weight.users)
        with gm.graph.inserting_after(weight):
            gathered = gm.graph.call_function(torch.ops.aten.repeat.default, (weight, (2, 1)))
        for user in users:
            user.replace_input_with(weight, gathered)
        gm.recompile()
        model.weight.data = torch.ones(2, 4)
        graph_metadata.propagate_fake_values(gm, examples, model)
        self.assertEqual(tuple(weight.meta["val"].shape), (2, 4))
        self.assertEqual(tuple(gathered.meta["val"].shape), (4, 4))
        output = next(node for node in gm.graph.nodes if node.op == "output")
        self.assertEqual(tuple(output.args[0].meta["val"].shape), (3, 4))

    def test_cpu_and_disabled_graphs_do_not_load_backend(self):
        """CPU use and defaults retain normal FX execution."""
        gm = make_fx(lambda value: value.sin())(torch.ones(2))
        with patch.object(passes, "prepare_aclgraph_runtime") as prepare:
            self.assertIs(passes.ACLGraphPass().run(gm, PassConfig(aclgraph_mode="static")), gm)
            device_graph = self._graph()
            self.assertIs(passes.ACLGraphPass().run(device_graph, PassConfig()), device_graph)
            prepare.assert_not_called()


class TestACLGraphIntegration(unittest.TestCase):
    """Check configuration projection, replacement graphs and cleanup owners."""

    def test_config_validation_and_projection(self):
        """Capture is opt-in, YAML modes are validated, and projection preserves it."""
        self.assertEqual(PassConfig().aclgraph_mode, "off")
        self.assertEqual(PassConfig().aclgraph_max_capture_regions, 0)
        self.assertEqual(PassConfig().aclgraph_min_capture_nodes, 0)
        self.assertEqual(CompileConfig().aclgraph_min_capture_nodes, 0)
        self.assertNotIn("aclgraph", [entry.name for entry in PassPipeline.from_config(PassConfig()).passes])
        for count in (-1, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "aclgraph_max_capture_regions"):
                PassConfig(aclgraph_max_capture_regions=count)
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "aclgraph_max_capture_regions"):
                CompileConfig(aclgraph_max_capture_regions=count)
        for minimum in (-1, True, False, 1.5, "2"):
            with self.subTest(minimum=minimum), self.assertRaisesRegex(ValueError, "aclgraph_min_capture_nodes"):
                PassConfig(aclgraph_min_capture_nodes=minimum)
            with self.subTest(minimum=minimum), self.assertRaisesRegex(ValueError, "aclgraph_min_capture_nodes"):
                CompileConfig(aclgraph_min_capture_nodes=minimum)
        with self.assertRaises(ValueError):
            PassConfig(aclgraph_mode="unknown")
        for mode in ("static", "dynamic"):
            for options in ({"pp_enabled": True}, {"inductor_mode": "regional"}, {"inductor_mode": "full"}):
                with self.subTest(mode=mode, options=options), self.assertRaisesRegex(
                    ValueError, "ACLGraph currently requires"
                ):
                    PassConfig(aclgraph_mode=mode, **options)
            graph = torch.fx.symbolic_trace(torch.nn.Identity())
            for compiled_mode in ("regional", "full"):
                graph.meta["inductor_compiled"] = compiled_mode
                with self.subTest(mode=mode, compiled_mode=compiled_mode), self.assertRaisesRegex(
                    ValueError, "already compiled with Inductor"
                ):
                    passes.ACLGraphPass().run(graph, PassConfig(aclgraph_mode=mode))
        with self.assertRaisesRegex(ValueError, "use_joint_graph"):
            CompileConfig(aclgraph_mode="static")
        config = SimpleNamespace(
            compile=CompileConfig(enabled=True, use_joint_graph=True, aclgraph_mode="dynamic",
                                  aclgraph_max_capture_regions=512, aclgraph_min_capture_nodes=8),
            fsdp_config=SimpleNamespace(dp_shard_size=1, edp_shard_size=1),
        )
        compiler = GraphCompiler(torch.nn.Linear(2, 2), lambda model, value: model(value).sum(),
                                 trainer_config=config, device=torch.device("cpu"))
        self.assertEqual(compiler.pass_config.aclgraph_mode, "dynamic")
        self.assertEqual(compiler.pass_config.aclgraph_max_capture_regions, 512)
        self.assertEqual(compiler.pass_config.aclgraph_min_capture_nodes, 8)

    def test_compiler_executes_replacement_graph(self):
        """The compiler must use the graph returned by a partitioning pass."""
        model = torch.nn.Linear(2, 2)
        compiler = GraphCompiler(model, lambda module, value: module(value).sum(),
                                 pass_config=PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        transformed = []

        def _replace(graph, **kwargs):
            del kwargs
            result = copy.deepcopy(graph)
            result.meta["replacement"] = True
            transformed.append(result)
            return result

        with patch("hyper_parallel.compile.compiler.PassPipeline.from_config") as factory:
            factory.return_value.run.side_effect = _replace
            compiler.forward_backward(value=torch.ones(2, 2))
        self.assertIs(compiler._joint_graph.graph_module, transformed[0])
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
        with patch("hyper_parallel.compile.compiler.teardown_aclgraph") as teardown:
            compiler.close()
            teardown.assert_called_once_with(transformed[0])
