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
"""Report host metrics directly to the selected SDKs on one configured rank."""

import importlib
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class OutputWriter:
    """Write SDK metrics only on report_rank (the last global rank by default)."""

    def __init__(self, config: Any, rank: int, run_id: str, world_size: int = 1) -> None:
        """Initialize SDKs only on the configured reporting rank."""
        self.config, self.rank, self.run_id = config, rank, run_id
        self.report_rank = config.report_rank if config.report_rank is not None else world_size - 1
        if self.report_rank >= world_size:
            raise ValueError("monitor.report_rank must be smaller than world_size")
        self.directory = Path(config.output_dir) / run_id
        self.failed_sinks = set()
        self.closed = False
        self.wandb, self.run, self.tensorboard = None, None, None
        if rank == self.report_rank and set(config.report_to) & {"wandb", "tensorboard"}:
            self.wandb, self.run, self.tensorboard = self._open_sinks()

    def emit(self, event: dict) -> None:
        """Deliver an already-decoded host record; no local metric files are created."""
        if self.closed or self.rank != self.report_rank:
            return
        record = {"run_id": self.run_id, "rank": self.rank, **event}
        if self.run is not None or self.tensorboard is not None:
            self._deliver(self.wandb, self.run, self.tensorboard, record)

    def _open_sinks(self) -> tuple[Any, Any, Any]:
        """Initialize optional SDK outputs without interrupting training on SDK failures."""
        wandb, run, tensorboard = None, None, None
        if "wandb" in self.config.report_to:
            try:
                wandb = importlib.import_module("wandb")
                run = wandb.init(
                    project=self.config.wandb.project,
                    mode=self.config.wandb.mode,
                    id=self.run_id,
                    resume="allow" if self.config.wandb.mode == "online" else None,
                )
                run.define_metric("global_step")
                for prefix in ("training", "performance", "data", "memory", "moe", "optimizer"):
                    run.define_metric(f"{prefix}/*", step_metric="global_step")
            except Exception as exc:  # pylint: disable=broad-exception-caught  # Optional SDK boundary.
                logger.warning("WandB unavailable: %s", exc)
        if "tensorboard" in self.config.report_to:
            try:
                module = importlib.import_module("torch.utils.tensorboard")
                tensorboard = module.SummaryWriter(str(self.directory / "tensorboard"))
            except Exception as exc:  # pylint: disable=broad-exception-caught  # Optional SDK boundary.
                logger.warning("TensorBoard unavailable: %s", exc)
        return wandb, run, tensorboard

    @staticmethod
    def _tables(wandb: Any, record: dict) -> dict:
        """Build native W&B tables for token frequencies and expert assignments."""
        event = record["event"]
        tables = {}
        if event == "datasets" and "top_tokens" in record:
            tables[f"data/top_tokens_rank_{record['rank']}"] = wandb.Table(
                columns=["step", "token_id", "count", "fraction"],
                data=[[record["step"], row["token_id"], row["count"], row["fraction"]] for row in record["top_tokens"]],
            )
        if event.startswith("expert_load") and ("counts" in record or "values" in record):
            distribution = "local_distribution" if event == "expert_load_local" else "distribution"
            tables[f"moe/{distribution}_rank_{record['rank']}"] = wandb.Table(
                columns=["step", "scope", "module", "expert_id", "assignments"],
                data=[
                    [record["step"], record.get("scope", "unknown"), record["module"], index, count]
                    for index, count in enumerate(record.get("counts", record.get("values", [])))
                ],
            )
        return tables

    @staticmethod
    def _scalars(record: dict) -> dict:
        metrics = record.get("metrics", {})
        scalars = {key: value for key, value in metrics.items() if isinstance(value, (int, float))}
        if record["event"] != "train_step":
            scope = f"rank_{record['rank']}/{record.get('module', record.get('call', 'all'))}"
            scalars = {f"{key}/{scope}": value for key, value in scalars.items()}
        return scalars

    def _write_wandb(self, wandb: Any, run: Any, record: dict, scalars: dict) -> None:
        # Scalar history and distribution tables share the optimizer-step axis.
        payload = {**scalars, **self._tables(wandb, record)}
        if payload:
            run.log({"global_step": record.get("step", 0), **payload})

    @staticmethod
    def _write_tensorboard(tensorboard: Any, record: dict, scalars: dict) -> None:
        for key, value in scalars.items():
            tensorboard.add_scalar(key, value, record.get("step", 0))

    def _sink_failure(self, name: str, exc: Exception) -> None:
        # Repeated filesystem/network errors must not flood the training log.
        if name not in self.failed_sinks:
            self.failed_sinks.add(name)
            logger.warning("Monitor %s output failed: %s", name, exc)

    def _deliver(self, wandb: Any, run: Any, tensorboard: Any, record: dict) -> None:
        """Isolate third-party SDK failures from the training loop."""
        scalars = self._scalars(record)
        if run is not None:
            try:
                self._write_wandb(wandb, run, record, scalars)
            except Exception as exc:  # pylint: disable=broad-exception-caught  # Optional SDK boundary.
                self._sink_failure("wandb", exc)
        if tensorboard is not None:
            try:
                self._write_tensorboard(tensorboard, record, scalars)
            except Exception as exc:  # pylint: disable=broad-exception-caught  # Optional SDK boundary.
                self._sink_failure("tensorboard", exc)

    def close(self) -> None:
        """Let each SDK finish its pending writes."""
        if self.closed:
            return
        self.closed = True
        for name, sink in (("wandb", self.run), ("tensorboard", self.tensorboard)):
            if sink is not None:
                try:
                    if name == "wandb":
                        sink.finish()
                    else:
                        sink.close()
                except Exception as exc:  # pylint: disable=broad-exception-caught  # Optional SDK boundary.
                    self._sink_failure(name, exc)
