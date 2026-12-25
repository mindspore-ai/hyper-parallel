# Copyright 2025-2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainer-side logging helpers.

Split out of the former ``auto_models/components/utils/helper.py`` in stage 7
(05 §10.4); function names and signatures are unchanged.
"""

__all__ = [
    "create_logger",
    "disable_warning",
    "enable_third_party_logging",
    "finish_config_logging",
    "setup_logging",
]

import logging as builtin_logging
import os
import warnings
from pathlib import Path

import torch.distributed as dist
import transformers


LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s:%(lineno)d: %(message)s"

logger = builtin_logging.getLogger(__name__)


def _is_rank_0() -> bool:
    """True if global rank 0 (or distributed not initialized)."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def _rank_log_path(root: Path, rank: int) -> Path:
    """Use the elastic agent's shared attempt directory for static rendezvous."""
    run = os.getenv("TORCHELASTIC_RUN_ID", "none")
    error_file = Path(os.getenv("TORCHELASTIC_ERROR_FILE", ""))
    if run in ("", ".", "..", "none") or Path(run).name != run:
        run = error_file.parent.parent.parent.name or "local"
    attempt = int(os.getenv("TORCHELASTIC_RESTART_COUNT", "0"))
    return root / run / f"attempt_{attempt}" / f"rank_{rank}.log"


def setup_logging(log_dir: str | None = None, checkpoint_dir: str = "./checkpoints") -> None:
    """Install rank-local logging before distributed initialization."""
    root = builtin_logging.getLogger()
    rank = int(os.getenv("RANK", "0"))
    for handler in root.handlers[:]:
        if handler.name in ("trainer.console", "trainer.file"):
            root.removeHandler(handler)
            handler.close()

    handlers = []
    if rank == 0 and not any(type(handler) is builtin_logging.StreamHandler for handler in root.handlers):
        console = builtin_logging.StreamHandler()
        console.name = "trainer.console"
        handlers.append(console)
    if log_dir or "RANK" in os.environ:
        directory = Path(log_dir) if log_dir else Path(checkpoint_dir).parent / "logs"
        path = _rank_log_path(directory, rank)
        path.parent.mkdir(parents=True, exist_ok=True)
        output = builtin_logging.FileHandler(path, encoding="utf-8")
        output.name = "trainer.file"
        handlers.append(output)

    root.setLevel(builtin_logging.INFO)
    for handler in handlers:
        handler.setFormatter(builtin_logging.Formatter(LOG_FORMAT))
        root.addHandler(handler)


def _info_rank0(message: str) -> None:
    """Log an informational message on global rank zero."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(message)


def create_logger(name: str | None = None) -> builtin_logging.Logger:
    """Use the common Trainer handler, including for loggers created at import time."""
    return builtin_logging.getLogger(name)


class _ConfigLoadFilter(builtin_logging.Filter):
    """Model and tokenizer construction can independently read the same HF config."""

    def __init__(self) -> None:
        super().__init__()
        self.seen = set()

    def filter(self, record: builtin_logging.LogRecord) -> bool:
        if record.levelno != builtin_logging.INFO:
            return True
        message = record.getMessage()
        # BaseTrainer logs the resolved model config after applying training overrides.
        if message.startswith("Model config "):
            return False
        if not message.startswith("loading configuration file "):
            return True
        if message in self.seen:
            return False
        self.seen.add(message)
        return True


def finish_config_logging() -> None:
    """Release startup-only filters so later reloads remain visible."""
    config_logger = builtin_logging.getLogger("transformers.configuration_utils")
    for existing in config_logger.filters[:]:
        if isinstance(existing, _ConfigLoadFilter):
            config_logger.removeFilter(existing)


def enable_third_party_logging(verbose: bool = True) -> None:
    """Route Transformers through the Trainer, preserving warnings on all ranks."""
    finish_config_logging()
    if verbose:
        builtin_logging.getLogger("transformers.configuration_utils").addFilter(_ConfigLoadFilter())
        transformers.logging.set_verbosity_info()
    else:
        transformers.logging.set_verbosity_warning()
    transformers.logging.disable_default_handler()
    transformers.logging.enable_propagation()


def disable_warning() -> None:
    """
    Enables warning filter.
    """
    # pyiceberg is an optional dependency; import lazily so that importing this
    # module does not require it.
    from pyiceberg.metrics import LoggingMetricsReporter  # pylint: disable=import-outside-toplevel

    builtin_logging.basicConfig(level=builtin_logging.ERROR)
    warnings.simplefilter("ignore")
    LoggingMetricsReporter()
    reporter_logger = builtin_logging.getLogger(LoggingMetricsReporter.__name__)
    # PyIceberg exposes no public logger setter; retain its class-level reporter binding.
    setattr(LoggingMetricsReporter, "_logger", reporter_logger)
    reporter_logger.setLevel(builtin_logging.WARNING)
    reporter_logger.propagate = False


if os.getenv("DISABLE_WARNINGS", "0").lower() in ["true", "1"]:
    disable_warning()
