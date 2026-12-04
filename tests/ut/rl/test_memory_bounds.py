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
"""Regression checks for bounded probabilities and asynchronous cleanup."""

import asyncio
import io
import threading

import pytest
import torch
from torch.utils.checkpoint import DefaultDeviceType

from rl.workers.adapters.token_log_probs import chunked_token_log_probs, chunked_logits_log_probs
from rl.agentic.core import gateway_transport
from rl.agentic.core.gateway_transport import read_bounded
from rl.agentic.ds_harness import harness
from rl.agentic.ds_harness.gateway import _State
from rl.agentic.codex.harness import _CapturedLines, _classify_codex_events, _COMPACTION_WARNING


@pytest.fixture(autouse=True)
def cpu_checkpoint_device():
    """Match the existing RL CPU checkpoint tests without initializing NPU."""
    previous = DefaultDeviceType.get_device_type()
    DefaultDeviceType.set_device_type("cpu")
    yield
    DefaultDeviceType.set_device_type(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_probabilities_preserve_gradients_and_hidden_storage(dtype):
    """Noncontiguous multi-batch inputs retain only the original decoder storage."""
    torch.manual_seed(4)
    states = torch.randn(2, 11, 7, dtype=dtype, requires_grad=True)
    hidden = states[:, :-1]
    weight = torch.randn(7, 13, dtype=dtype, requires_grad=True)
    targets = torch.randint(13, (2, 10))
    mask = torch.rand(2, 10) > 0.4
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda value: saved.append(value) or value, lambda value: value):
        actual = chunked_token_log_probs(hidden, targets, lambda value: value @ weight,
                                         position_mask=mask, chunk_size=3)
    assert all(value.untyped_storage().data_ptr() == states.untyped_storage().data_ptr()
               for value in saved if value.requires_grad and value.shape[-1:] == (7,))
    expected = (hidden @ weight).float().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1) * mask
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(actual.sum(), (states, weight), retain_graph=True)
    reference = torch.autograd.grad(expected.sum(), (states, weight))
    for value, baseline in zip(gradients, reference):
        torch.testing.assert_close(value, baseline, atol=0.04 if dtype == torch.bfloat16 else 1e-5, rtol=0.02)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fallback_probabilities_and_gradients(dtype):
    """Fallback forward and backward remain equivalent across chunk boundaries."""
    logits = torch.randn(2, 1030, 17, dtype=dtype, requires_grad=True)
    targets = torch.randint(17, (2, 1030))
    actual = chunked_logits_log_probs(logits, targets)
    expected = logits.float().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected.sum(), logits)[0])


@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_registration_is_released_and_cannot_arrive_late(monkeypatch, tmp_path, cancelled):
    """A committed POST with a lost response must not leave a live session."""
    state = _State("http://backend", "model", 1)
    program = object.__new__(harness.DeepSeekAgentProgram)
    program.config = {"max_turns": 1}
    program.policy_version = 0
    monkeypatch.setattr(program, "_prepare_directories", lambda identity: (tmp_path, tmp_path, tmp_path))
    monkeypatch.setattr(program, "_generation_settings", lambda: {})
    program.admin_url = "http://gateway"
    program.admin_token = "test-admin-token"
    released = []
    entered, release = threading.Event(), threading.Event()
    def request(method, url, payload, timeout, **options):
        assert timeout > 0 and options == {"admin_token": program.admin_token}
        if method == "POST":
            state.register(payload["session_id"], payload)
            if cancelled:
                entered.set()
                release.wait(5)
                return {}
            raise OSError("lost response")
        identity = url.rsplit("/", 1)[-1]
        state.remove(identity)
        released.append(identity)
        return {}
    monkeypatch.setattr(harness, "_http_json", request)
    async def cancel_registration():
        task = asyncio.create_task(program.run())
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    if cancelled:
        asyncio.run(cancel_registration())
    else:
        with pytest.raises(OSError, match="lost response"):
            asyncio.run(program.run())
    assert not state.sessions and len(released) == 1
    with pytest.raises(ValueError, match="released"):
        state.register(released[0], {"policy_version": 0, "max_completions": 1})
    for index in range(4096):
        state.released_sessions.add(str(index))
    assert released[0] in state.released_sessions
    state.released_sessions.close()


def test_body_bounds_and_disk_log_evidence(tmp_path, monkeypatch):
    """Reject oversized HTTP bodies and retain early errors without a full memory log."""
    with pytest.raises(ValueError, match="byte limit"):
        read_bounded(io.BytesIO(b"x" * 11), 10)
    reads = []
    class Response(io.BytesIO):
        def read(self, size=-1):
            """Record the actual read bound used by the transport."""
            reads.append(size)
            return super().read(size)
    monkeypatch.setattr(gateway_transport.urllib.request, "urlopen",
                        lambda *args, **kwargs: Response(b'{"ok":true}'))
    assert gateway_transport.request_gateway_json("test", "GET", "http://local", None, 1,
                                                  max_response_bytes=None)["ok"]
    assert reads == [32 * 1024 * 1024 + 1]
    path = tmp_path / "events.jsonl"
    lines = ['{"type":"error","message":"early failure"}'] + ["{}"] * 1000
    path.write_text("\n".join(lines) + "\n")
    captured = _CapturedLines(path)
    for line in lines:
        captured.append(line)
    assert list.__len__(captured) == 20 and len(captured) == len(lines)
    assert _classify_codex_events(captured)[2][0]["message"] == "early failure"

    warning = '{"type":"item.completed","item":{"type":"error","message":"%s"}}'
    events = [warning % _COMPACTION_WARNING] * 1000 + [
        '{"type":"item.completed","item":{"type":"agent_message","text":"done"}}'
    ]
    answer, diagnostics, failures = _classify_codex_events(events)
    assert answer == "done" and len(diagnostics) == 256 and not failures
