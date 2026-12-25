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
"""Tests for Trainer logging destinations and formatting."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hyper_parallel.trainer.runtime.logging import LOG_FORMAT, _ConfigLoadFilter, create_logger, setup_logging


class TestLogging(unittest.TestCase):
    """Check the shared formatter and handler ownership."""

    def test_config_dump(self) -> None:
        """Hide model dumps during startup while keeping diagnostics and other INFO records."""
        check = _ConfigLoadFilter()
        record = logging.LogRecord("transformers.configuration_utils", logging.INFO, "", 1,
                                   "Model config %s", ("Qwen3Config {}",), None)
        self.assertFalse(check.filter(record))
        for level in (logging.DEBUG, logging.WARNING, logging.ERROR):
            record.levelno = level
            self.assertTrue(check.filter(record))
        record.levelno = logging.INFO
        record.msg, record.args = "Using configuration defaults", ()
        self.assertTrue(check.filter(record))

    def test_common_format(self) -> None:
        """Repeated lookup keeps the same logger and a numeric source line."""
        name = "hyper_parallel.test.format"
        logger = create_logger(name)
        self.assertIs(logger, create_logger(name))
        self.assertFalse(logger.handlers)
        record = logger.makeRecord(name, logging.INFO, "base.py", 385, "ready", (), None)
        self.assertTrue(logging.Formatter(LOG_FORMAT).format(record).endswith(
            " - INFO - hyper_parallel.test.format:385: ready"
        ))

    def test_config_reloads(self) -> None:
        """Suppress only repeated HF config INFO messages during the same build."""
        check = _ConfigLoadFilter()
        record = logging.LogRecord("transformers.configuration_utils", logging.INFO, "", 1,
                                   "loading configuration file a/config.json", (), None)
        self.assertTrue(check.filter(record))
        self.assertFalse(check.filter(record))
        self.assertTrue(_ConfigLoadFilter().filter(record))
        record.levelno = logging.WARNING
        self.assertTrue(check.filter(record))
        record.levelno = logging.INFO
        record.msg = "loading configuration file b/config.json"
        self.assertTrue(check.filter(record))

    def test_rank_files(self) -> None:
        """Repeated setup writes once per global rank in the current attempt."""
        root = logging.RootLogger(logging.WARNING)
        with tempfile.TemporaryDirectory() as directory, patch.object(logging, "root", root), patch.dict(
            "os.environ", TORCHELASTIC_RUN_ID="run", TORCHELASTIC_RESTART_COUNT="1"
        ):
            for rank in ("1", "9"):
                with patch.dict("os.environ", RANK=rank):
                    setup_logging(directory)
                    setup_logging(directory)
                    root.info("worker %s", rank)
                path = Path(directory) / "run" / "attempt_1" / f"rank_{rank}.log"
                self.assertEqual(path.read_text().count("worker"), 1)
                self.assertIn(f"worker {rank}", path.read_text())
            for handler in root.handlers:
                handler.close()
