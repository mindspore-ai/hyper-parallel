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
"""Restore PEFT state from real DCP files with only process-group operations mocked."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.checkpoint.dcp_checkpointer import DistributedCheckpointer
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback


_BACKEND = 'hyper_parallel.components.checkpoint.dcp_checkpointer'
_CALLBACK = 'hyper_parallel.trainer.callbacks.checkpoint_callback'


class TestPEFTCheckpointRestore(unittest.TestCase):
    """Missing or obsolete trainable tensors must fail before model mutation."""

    def setUp(self) -> None:
        """Create a CPU model and isolate checkpoint files and collectives."""
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for name, result in (('get_rank', 0), ('get_world_size', 1), ('barrier', None)):
            self.stack.enter_context(patch(f'hyper_parallel.core.distributed_checkpoint.api.dist.{name}',
                                           return_value=result))
        self.stack.enter_context(patch(f'{_BACKEND}._empty_cache'))
        self.stack.enter_context(patch(f'{_CALLBACK}.empty_cache'))
        self.model = nn.Module()
        self.model.a = nn.Parameter(torch.tensor([11.0]))
        self.model.b = nn.Parameter(torch.tensor([37.0]))
        self.model.frozen = nn.Parameter(torch.tensor([23.0]), requires_grad=False)
        self.callback = CheckpointerCallback.__new__(CheckpointerCallback)
        self.callback._pending_optimizer_restore = None
        self.callback._pending_optimizer_load_plan = None
        self.callback._pending_scheduler_state = None
        self.callback._is_peft = True
        self.callback._restore_optimizer = False
        self.callback._restore_train_state = False
        self.callback._restore_dataloader_state = False
        self.callback.trainer = SimpleNamespace(model=self.model, optimizer=None,
                                                config=SimpleNamespace(model_init_dtype=None),
                                                state=SimpleNamespace(global_step=0))
        self.callback.checkpointer = DistributedCheckpointer()
        self.stack.enter_context(patch.object(self.callback, '_resume_position', return_value=(0, 0)))

    def test_restore_requires_exact_trainable_keys_before_loading(self) -> None:
        """Regression case.

        Feature: PEFT resume.
        Description: Missing and extra saved tensors.
        Expectation: No partial mutation.
        """
        for state, missing_name in (({'a': torch.tensor([5.0])}, 'b'),
                                    ({'a': torch.tensor([5.0]), 'b': torch.tensor([7.0]),
                                      'retired': torch.tensor([9.0])}, 'retired')):
            with self.subTest(keys=tuple(state)), tempfile.TemporaryDirectory() as root:
                directory = str(Path(root) / "global_step_1")
                self.callback.checkpointer.save(directory, {'model': state}, global_step=1)
                self.callback._restore_from = directory
                with self.assertRaisesRegex(RuntimeError, missing_name):
                    self.callback._load_checkpoint()
                self.assertEqual(self.model.a.item(), 11.0)
                self.assertEqual(self.model.b.item(), 37.0)

    def test_partial_model_restore_keeps_missing_adapter_and_frozen_weights(self) -> None:
        """Model/all modes permit missing adapters without weakening the frozen namespace check."""
        for mode in ("model", "all"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                with torch.no_grad():
                    self.model.a.fill_(11.0)
                    self.model.b.fill_(37.0)
                self.callback.checkpointer.partial_load_mode = mode
                directory = str(Path(root) / "global_step_1")
                self.callback.checkpointer.save(directory, {'model': {'a': torch.tensor([5.0])}}, global_step=1)
                self.callback._restore_from = directory
                with self.assertLogs(_BACKEND, level="WARNING"):
                    self.callback._load_checkpoint()
                self.assertEqual(self.model.a.item(), 5.0)
                self.assertEqual(self.model.b.item(), 37.0)
                self.assertEqual(self.model.frozen.item(), 23.0)

    def test_complete_adapter_restores_without_frozen_weights(self) -> None:
        """Regression case.

        Feature: PEFT subset.
        Description: Restore trainable tensors only.
        Expectation: Frozen base is preserved.
        """
        with tempfile.TemporaryDirectory() as root:
            directory = str(Path(root) / "global_step_1")
            self.callback.checkpointer.save(directory, {'model': {'a': torch.tensor([5.0]),
                                                                  'b': torch.tensor([7.0])}}, global_step=1)
            self.callback._restore_from = directory
            self.callback._load_checkpoint()
        self.assertEqual(self.model.a.item(), 5.0)
        self.assertEqual(self.model.b.item(), 7.0)
        self.assertEqual(self.model.frozen.item(), 23.0)

    def test_weights_only_accepts_full_model_without_loading_frozen_state(self) -> None:
        """A full checkpoint may supply adapter weights without replacing the frozen base."""
        self.model.register_buffer('scale', torch.tensor([13.0]))
        state = {'a': torch.tensor([5.0]), 'b': torch.tensor([7.0]),
                 'frozen': torch.tensor([99.0]), 'scale': torch.tensor([101.0])}
        with tempfile.TemporaryDirectory() as root:
            directory = str(Path(root) / "global_step_1")
            self.callback.checkpointer.save(directory, {'model': state}, global_step=1)
            self.callback._restore_from = directory
            self.callback._load_checkpoint()
        self.assertEqual(self.model.a.item(), 5.0)
        self.assertEqual(self.model.b.item(), 7.0)
        self.assertEqual(self.model.frozen.item(), 23.0)
        self.assertEqual(self.model.scale.item(), 13.0)

    def test_full_checkpoint_still_rejects_missing_or_unknown_trainable_keys(self) -> None:
        """Known frozen extras cannot hide missing adapters or obsolete parameter names."""
        for extra, missing_name in (({}, 'b'), ({'b': torch.tensor([7.0]), 'retired': torch.tensor([9.0])}, 'retired')):
            with self.subTest(extra=tuple(extra)), tempfile.TemporaryDirectory() as root:
                directory = str(Path(root) / "global_step_1")
                state = {'a': torch.tensor([5.0]), 'frozen': torch.tensor([99.0]), **extra}
                self.callback.checkpointer.save(directory, {'model': state}, global_step=1)
                self.callback._restore_from = directory
                with self.assertRaisesRegex(RuntimeError, missing_name):
                    self.callback._load_checkpoint()
                self.assertEqual(self.model.a.item(), 11.0)
                self.assertEqual(self.model.b.item(), 37.0)
                self.assertEqual(self.model.frozen.item(), 23.0)

    def test_resume_keeps_exact_trainable_namespace(self) -> None:
        """Restoring optimizer or training state must not silently accept a different PEFT namespace."""
        state = {'a': torch.tensor([5.0]), 'b': torch.tensor([7.0]), 'frozen': torch.tensor([99.0])}
        with tempfile.TemporaryDirectory() as root:
            directory = str(Path(root) / "global_step_1")
            self.callback.checkpointer.save(directory, {'model': state}, global_step=1)
            self.callback._restore_from = directory
            for optimizer, training in ((True, False), (False, True), (True, True)):
                with self.subTest(optimizer=optimizer, training=training):
                    self.callback._restore_optimizer = optimizer
                    self.callback._restore_train_state = training
                    with self.assertRaisesRegex(RuntimeError, 'frozen'), patch.object(
                            self.callback, '_collect_extra_state', return_value={}), patch.object(
                            self.callback.checkpointer, 'load') as load:
                        self.callback._load_checkpoint()
                    load.assert_not_called()
                    self.assertEqual(self.model.a.item(), 11.0)
                    self.assertEqual(self.model.b.item(), 37.0)

    def test_global_key_check_accepts_disjoint_pipeline_ownership(self) -> None:
        """Regression case.

        Feature: PP preflight.
        Description: Ranks request disjoint keys.
        Expectation: Compare the global union.
        """
        metadata = SimpleNamespace(state_dict_metadata={'model.a': None, 'model.b': None})
        with patch(f'{_BACKEND}.FileSystemReader') as reader, patch(f'{_BACKEND}.dist') as distributed:
            reader.return_value.load_metadata.return_value = metadata
            distributed.is_available.return_value = True
            distributed.is_initialized.return_value = True
            distributed.get_world_size.return_value = 2
            distributed.get_rank.return_value = 0
            distributed.all_gather_object.side_effect = (
                lambda results, local: results.__setitem__(slice(None), [local, ({'b'}, set(), {'a', 'b'}, None)]))
            self.callback.checkpointer.validate_model_keys('unused', {'a'})
            distributed.all_gather_object.assert_called_once()

    def test_weights_only_checks_global_frozen_namespace(self) -> None:
        """Known PP-local frozen extras are optional; missing adapters and unknown extras still fail."""
        metadata = SimpleNamespace(state_dict_metadata={'model.a': None, 'model.local_frozen': None})
        with patch(f'{_BACKEND}.FileSystemReader') as reader, patch(f'{_BACKEND}.dist') as distributed:
            reader.return_value.load_metadata.return_value = metadata
            distributed.is_available.return_value = True
            distributed.is_initialized.return_value = True
            distributed.get_world_size.return_value = 2
            distributed.get_rank.return_value = 0
            peer = ({'b'}, {'peer_frozen'}, {'b', 'peer_frozen'}, None)
            distributed.all_gather_object.side_effect = (
                lambda results, local: results.__setitem__(slice(None), [local, peer]))
            self.callback.checkpointer.validate_model_keys('unused', {'a'}, allowed_extra_keys={'local_frozen'})
            distributed.all_gather_object.assert_called_once()
            peer[2].remove('b')
            with self.assertRaisesRegex(RuntimeError, r"missing=\['model\.b'\]"):
                self.callback.checkpointer.validate_model_keys('unused', {'a'}, allowed_extra_keys={'local_frozen'})
            peer[2].add('b')
            peer[2].add('retired')
            with self.assertRaisesRegex(RuntimeError, r"unexpected=\['model\.retired'\]"):
                self.callback.checkpointer.validate_model_keys('unused', {'a'}, allowed_extra_keys={'local_frozen'})
