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


# pylint: disable=forbidden-backend-import
"""Golden raw-payload equivalence for input-identity digest collectives."""
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.tools.model_integration.tensor_probes import InputIdentityRecorder
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestInputIdentityDigest(unittest.TestCase):
    """Keep the exact fingerprint while avoiding full CP1 tensor exchanges."""

    def _recorder(self, dp=0, cp=0, tp=0, cp_size=1):
        mesh = SimpleNamespace(dp_rank=dp, cp_rank=cp, tp_rank=tp, pp_rank=0, cp_size=cp_size)
        recorder = InputIdentityRecorder(mesh, cp_replicated_forward_fields=("shared",))
        recorder.begin_step()
        return recorder

    def _payload(self, recorder):
        return {"coordinates": recorder._coordinates(), "entries": recorder._entries}

    def _digests(self, payload):
        return {
            "coordinates": payload["coordinates"],
            "entries": [],
            "component_hashes": InputIdentityRecorder._entry_component_hashes(
                InputIdentityRecorder._group_input_entries([payload])
            ),
        }

    def _finish(self, recorder, gathered, callback=None):
        def _gather(destination, payload):
            if callback is not None:
                callback(payload)
            destination[:] = gathered

        prefix = "hyper_parallel.tools.model_integration.tensor_probes.dist."
        with patch(prefix + "is_available", return_value=True), patch(
            prefix + "is_initialized", return_value=True
        ), patch(prefix + "get_world_size", return_value=len(gathered)), patch(
            prefix + "all_gather_object", side_effect=_gather
        ):
            return recorder.finish_step()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_digest_collective_is_identical_to_raw_global_fingerprint(self):
        """Feature: input identity digest.
        Description: Digest collective is identical to raw global fingerprint.
        Expectation: The declared model/data contract and failure checks hold."""
        recorders = []
        for dp, tp in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            recorder = self._recorder(dp=dp, tp=tp)
            for micro in range(2):
                tokens = torch.arange(256).reshape(2, 128) + dp * 256 + micro * 512
                recorder.record(
                    {
                        "input_ids": tokens,
                        "attention_mask": torch.ones(2, 1, 128, 128, dtype=torch.bool).tril(),
                        "nested": {"positions": torch.arange(128).expand(2, -1)},
                    },
                    {"labels": tokens + 1, "scalar": torch.tensor(1.0)},
                )
            recorders.append(recorder)
        raw = [self._payload(item) for item in recorders]
        expected = InputIdentityRecorder._canonical_global_hash(raw)
        digests = [self._digests(item) for item in raw]
        for recorder in recorders:

            def _check(payload):
                self.assertEqual(payload["entries"], [])
                self.assertLess(len(pickle.dumps(payload)), len(pickle.dumps(self._payload(recorder))) / 10)

            result = self._finish(recorder, list(reversed(digests)), _check)
            self.assertEqual(result["global_sha256"], expected)
            self.assertEqual(result["rank_count"], 4)
            self.assertEqual(result["micro_steps"], 2)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_changed_input_still_changes_the_digest(self):
        """Feature: input identity digest.
        Description: Changed input still changes the digest.
        Expectation: The declared model/data contract and failure checks hold."""
        left, right = self._recorder(), self._recorder()
        left.record({"input_ids": torch.tensor([[1, 2, 3]])}, {"labels": torch.tensor([[2, 3, 4]])})
        right.record({"input_ids": torch.tensor([[1, 2, 9]])}, {"labels": torch.tensor([[2, 3, 4]])})
        a = self._finish(left, [self._digests(self._payload(left))])
        b = self._finish(right, [self._digests(self._payload(right))])
        self.assertNotEqual(a["global_sha256"], b["global_sha256"])
        self.assertEqual(a["global_sha256"], InputIdentityRecorder._canonical_global_hash([self._payload(left)]))
        self.assertEqual(b["global_sha256"], InputIdentityRecorder._canonical_global_hash([self._payload(right)]))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_context_parallel_retains_raw_tensor_reconstruction(self):
        """Feature: input identity digest.
        Description: Context parallel retains raw tensor reconstruction.
        Expectation: The declared model/data contract and failure checks hold."""
        recorders = [self._recorder(cp=index, cp_size=2) for index in range(2)]
        for index, recorder in enumerate(recorders):
            recorder.record(
                {"input_ids": torch.arange(index * 4, (index + 1) * 4).reshape(1, 4), "shared": torch.tensor([1, 2])},
                {"labels": torch.arange(4).reshape(1, 4)},
            )
        raw = [self._payload(item) for item in recorders]

        def _check(payload):
            self.assertNotIn("component_hashes", payload)
            self.assertTrue(torch.is_tensor(payload["entries"][0]["tensor"]))

        result = self._finish(recorders[0], raw, _check)
        self.assertEqual(result["global_sha256"], InputIdentityRecorder._canonical_global_hash(raw))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_malformed_digest_payload_fails_closed(self):
        """Feature: input identity digest.
        Description: Malformed digest payload fails closed.
        Expectation: The declared model/data contract and failure checks hold."""
        recorder = self._recorder()
        recorder.record({"input_ids": torch.ones(1, 2, dtype=torch.int64)}, {})
        with self.assertRaisesRegex(RuntimeError, "malformed components"):
            self._finish(recorder, [{"coordinates": recorder._coordinates(), "entries": []}])


if __name__ == "__main__":
    unittest.main()
