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
"""Trainer-owned recorder lifecycle; device work stays on the training thread."""

import json
import logging
import os
import re
import uuid
from functools import partial
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.dtensor import SkipDTensorDispatch
from hyper_parallel.trainer.config.monitor import MonitorConfig
from .datasets import DatasetStatsRecorder
from .experts import ExpertLoadRecorder
from .output import OutputWriter

logger = logging.getLogger(__name__)


class MonitorSession:
    """Own small detached summaries, CPU events and deterministic sampling decisions."""

    def __init__(self, trainer: Any) -> None:
        """Own recorder state for one trainer without retaining forward activations."""
        self.trainer = trainer
        self.config = getattr(trainer.config, "monitor", MonitorConfig(enabled=False))
        self.enabled = self.config.enabled
        self.rank = int(os.environ.get("RANK", "0"))
        self.run_id = os.environ.get("WANDB_RUN_ID") or uuid.uuid4().hex
        self.load_state_dict({"run_id": self.run_id})
        self.writer = None
        self.pending = []
        self.world_size = getattr(trainer, "world_size", 1)
        self.report_rank = self.config.report_rank if self.config.report_rank is not None else self.world_size - 1
        self.dataset = DatasetStatsRecorder(self.config.datasets)
        self.step = 0
        self.micro_step = 0
        self.in_step = False
        self.forward_active = False
        self.events = []
        self.unavailable_reasons = set()
        self.expert_recorder = ExpertLoadRecorder()
        self.names = {}
        self.parameter_names = {}
        self.ns_tensor_names = {}
        self.gradient_hooks = []
        self.gradient_norms = {}
        self.gradient_generation = 0
        self.losses = {}
        self.ns_calls = 0
        self.console_metrics = {}
        self.compiled_model = False
        self.closed = False

    def initialize(self) -> None:
        """Share a run identity once after distributed setup, before any output."""
        self.rank = getattr(self.trainer, "global_rank", self.rank)
        self.world_size = getattr(self.trainer, "world_size", 1)
        self.report_rank = self.config.report_rank if self.config.report_rank is not None else self.world_size - 1
        if self.report_rank >= self.world_size:
            raise ValueError("monitor.report_rank must be smaller than world_size")
        if not self.enabled:
            return
        if dist.is_available() and dist.is_initialized():
            identity = [self.run_id if self.rank == 0 else None]
            dist.broadcast_object_list(identity, src=0)
            self.run_id = identity[0]

    def bind_model(self) -> None:
        """Bind observers and parameter hooks before the first training unshard."""
        for module in self.trainer.model.modules():
            if getattr(module, "monitor_expert_count", None) is not None:
                module.statistics_callback = None
        self.compiled_model = False
        if self.enabled:
            self.names = {id(module): name or "<root>" for name, module in self.trainer.model.named_modules()}
            self.parameter_names = {id(parameter): name for name, parameter in self.trainer.model.named_parameters()}
            self.expert_recorder = ExpertLoadRecorder()
            if self.config.moe.enabled:
                for name, module in self.trainer.model.named_modules():
                    if getattr(module, "monitor_expert_count", None) is None:
                        continue
                    if self.config.moe.layers is not None:
                        layer = re.search(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)", name)
                        if layer is None:
                            self.unavailable("expert_layer_selection", f"cannot resolve layer index for {name}")
                            continue
                        if int(layer.group(1)) not in self.config.moe.layers:
                            continue
                    reference = getattr(module, "tokens_per_expert", None)
                    if reference is None:
                        reference = next(module.parameters())
                    self.expert_recorder.register(name or "<root>", module.monitor_expert_count, reference.device)
                    module.statistics_callback = self.record_expert_statistics
                if self.config.moe.layers is not None and not self.expert_recorder.specs:
                    self.unavailable("expert_layer_selection", "no selected instrumented MoE layers on this rank")
            if getattr(getattr(self.trainer.config, "compile", None), "enabled", False):
                self.compiled_model = True
                self.unavailable(
                    "compiled_tensor_recorders", "compiled regions omit Python observations; no graph breaks inserted"
                )

        self._bind_gradient_hooks()

    def _bind_gradient_hooks(self) -> None:
        """Register on stable parameters; HSDP migrates their backward hooks on unshard."""
        self.gradient_generation += 1
        for handle in self.gradient_hooks:
            handle.remove()
        self.gradient_hooks.clear()
        selector = self.config.local_grad_norm
        if not self.enabled or not selector or self.compiled_model:
            return
        names = [selector] if isinstance(selector, str) else selector
        patterns = [] if selector is True else [re.compile(pattern) for pattern in names]
        for name, parameter in self.trainer.model.named_parameters():
            if parameter.requires_grad and (not patterns or any(pattern.search(name) for pattern in patterns)):
                hook = partial(self._record_gradient, name, self.gradient_generation)
                self.gradient_hooks.append(parameter.register_hook(hook))
        if not self.gradient_hooks:
            self.unavailable("local_grad_norm", "no trainable parameter matched the configured names")

    def _record_gradient(self, name: str, generation: int, gradient: torch.Tensor) -> None:
        """Observe one backward's pre-reduction gradient without modifying or retaining it."""
        if (generation != self.gradient_generation or self.closed or self.compiled_model
                or not self.sampled(bool(self.config.local_grad_norm)) or torch.compiler.is_compiling()):
            return
        with torch.no_grad(), SkipDTensorDispatch():
            local = getattr(gradient, "_local_tensor", gradient).detach()
            if local.is_sparse:
                local = local.coalesce().values()
            norm = torch.linalg.vector_norm(local)  # pylint: disable=not-callable  # Torch C-extension callable.
            self.gradient_norms.setdefault(name, []).append(norm)

    def bind_optimizer(self, optimizer: Any) -> None:
        """Attach Muon collection before mixed-precision or swap wrappers are applied."""
        for leaf in getattr(optimizer, "chained_optimizers", (optimizer,)):
            if hasattr(leaf, "statistics_callback"):
                leaf.statistics_callback = self.record_component if self.enabled else None

    def record_expert_statistics(self, kind: str, owner: Any, values: dict) -> None:
        """Accept routing tensors only before postforward closes the logical forward."""
        if self.forward_active:
            self.record_component(kind, owner, values)

    def unavailable(self, metric: str, reason: str) -> None:
        """Expose unsupported coverage without publishing a misleading zero."""
        if (metric, reason) not in self.unavailable_reasons:
            self.unavailable_reasons.add((metric, reason))
            self._emit("unavailable", metric=metric, reason=reason)
            if not self.in_step and "console" in self.config.report_to:
                logger.warning("monitor: rank=%s unavailable/%s=%s", self.rank, metric, reason)

    def _emit(self, event: str, **fields: Any) -> None:
        """Deliver host records to console aggregation and configured outputs."""
        if not self.enabled or self.closed:
            return
        record = {"event": event, "step": self.step, **fields}
        self._collect_console_metrics(record)
        if self.writer is None:
            # Delay remote initialization until checkpoint restoration chooses the run ID.
            if len(self.events) < 256:
                self.events.append(record)
            return
        self.writer.emit(record)

    def _collect_console_metrics(self, record: dict) -> None:
        """Merge record fields into one rank-local step log."""
        event = record["event"]
        metrics = self.console_metrics
        suffix = f"/call_{record['call']}" if event == "ns_norm" else ""
        if event not in ("train_step", "local_grad_norm"):
            metrics.update({key + suffix: value for key, value in record.get("metrics", {}).items()})
        if event == "datasets":
            metrics.update({f"data/{key if key != 'packing_failures' else 'packing_failure_count'}": value
                            for key, value in record["counts"].items()})
            metrics.update({f"data/{key}": value for key, value in record.items()
                            if key not in ("event", "step", "scope", "counts")})
        elif event == "ns_norm":
            metrics[f"optimizer/ns_norm_values{suffix}"] = record["values"]
            metrics[f"optimizer/ns_norm_matrix_owners{suffix}"] = record["matrix_owners"]
        elif event == "local_micro_loss":
            key = f"training/local_micro_loss/{record['name']}/micro_{record['micro_step']}"
            metrics[key], metrics[key + "/tokens"] = record["values"]
        elif event == "local_grad_norm":
            metrics.setdefault("training/local_grad_norm", {})[record["parameter"]] = {
                "mean": float(f"{record['values'][0]:.6g}"),
                "max": float(f"{record['values'][1]:.6g}"),
                "micro_batches": record["micro_batches"],
            }
        elif event in ("expert_load", "expert_load_local") and record.keys() & {"counts", "values"}:
            prefix = "moe/local_distribution" if event == "expert_load_local" else "moe/distribution"
            metrics[f"{prefix}/{record['module']}"] = record.get("counts", record.get("values"))
        elif event == "flops_coverage":
            metrics["performance/flops_complete"] = record["complete"]
            if record["complete"]:
                metrics["performance/flops_blocks"] = record["blocks"]
            else:
                metrics["performance/flops_missing_blocks"] = record["missing_blocks"]
        elif event == "unavailable":
            module = f"/{record['module']}" if "module" in record else ""
            metrics[f"unavailable/{record['metric']}{module}"] = record["reason"]

    def _print_step_metrics(self, step: int) -> None:
        """Print and clear the completed step summary."""
        if "console" not in self.config.report_to:
            self.console_metrics.clear()
            return
        fields = [f"step={step}", f"rank={self.rank}"]
        for key, value in sorted(self.console_metrics.items()):
            formatted = f"{value:.6g}" if isinstance(value, (int, float)) else json.dumps(value, ensure_ascii=False)
            fields.append(f"{key}={formatted}")
        if not self.console_metrics:
            fields.append("status=no_collected_metrics")
        logger.info("training metrics: %s", " ".join(fields).replace("\n", "\\n").replace("\r", "\\r"))
        self.console_metrics.clear()

    def start_output(self) -> None:
        """Initialize optional SDK outputs after checkpoint identity restoration."""
        if not self.enabled or self.writer is not None:
            return
        self.writer = OutputWriter(self.config, self.rank, self.run_id, self.world_size)
        for event in self.events:
            self.writer.emit(event)
        self.events.clear()

    def sampled(self, config: Any) -> bool:
        """Sample local loss/norm at logging cadence; other recorders use sampler_steps."""
        if isinstance(config, bool):
            cadence = getattr(self.trainer.config.training, "logging_steps", 1)
            return self.enabled and self.in_step and config and cadence > 0 and self.step % cadence == 0
        return (
            self.enabled and self.in_step and getattr(config, "enabled", True) and self.step % config.sampler_steps == 0
        )

    def begin_step(self, step: int) -> None:
        """Reset step-local summaries before any forward or backward execution."""
        if not self.enabled:
            return
        self.step, self.micro_step, self.ns_calls = step, 0, 0
        self.ns_tensor_names.clear()
        self.in_step = True
        self.forward_active = False
        self.pending.clear()
        self.gradient_norms.clear()
        self.console_metrics.clear()
        self.dataset.reset()
        self.expert_recorder.begin_step(self.sampled(self.config.moe) and not self.compiled_model)
        self.losses.clear()

    def record_component(self, kind: str, owner: Any, values: dict) -> None:
        """Consume borrowed tensors synchronously; retain only bounded summaries."""
        if kind == "dataset" and self.sampled(self.config.datasets):
            self._record_dataset(values)
        elif kind == "expert_routes" and self.sampled(self.config.moe):
            name = self.names.get(id(owner))
            if name is not None:
                self.expert_recorder.record_routes(name, values["indices"], values["attempted"])
        elif kind == "expert_load" and self.sampled(self.config.moe):
            name = self.names.get(id(owner))
            if name is None:
                return
            self.expert_recorder.record(name, values["counts"])
        elif kind == "ns_inputs" and self.sampled(self.config.optimizer.ns_norm):
            name = self.parameter_names.get(id(values["parameter"]), "<unmapped>")
            for index, tensor in enumerate(values["tensors"]):
                self.ns_tensor_names[id(tensor)] = (name, index)
        elif kind == "ns_norm" and self.sampled(self.config.optimizer.ns_norm):
            tensor = values["values"].detach()
            norms = torch.linalg.vector_norm(tensor, dim=(-2, -1)).reshape(-1)  # pylint: disable=not-callable
            matrices, offset = [], 0
            for source, size in zip(values.get("tensors", ()), values.get("sizes", ())):
                name, index = self.ns_tensor_names.pop(id(source), ("<unmapped>", None))
                matrices.append({"parameter": name, "transform_index": index, "start": offset, "count": size})
                offset += size
            self._submit(
                "ns_norm",
                norms,
                {
                    "call": self.ns_calls,
                    "stage": "post_ns_pre_scale",
                    "matrix_owners": matrices,
                },
            )
            self.ns_calls += 1

    def _record_dataset(self, values: dict) -> None:
        """Prepare CPU supervision fields on the monitoring copy of the batch."""
        batch = values.get("batch")
        if batch is not None:
            batch = dict(batch)
            if "labels_are_shifted" in values and isinstance(batch.get("labels"), torch.Tensor):
                labels = batch["labels"]
                if labels.device.type == "cpu":
                    batch["loss_mask"] = labels >= 0
                    if values.get("eod_mask_loss"):
                        batch["loss_mask"] &= batch["input_ids"] != values["eod_token_id"]
                    if values["labels_are_shifted"]:
                        batch["shift_labels"] = labels
            self.dataset.record(batch)

    def record_loss(self, losses: Any, token_counts: dict) -> None:
        """Sample raw pre-reduction micro means plus token-weighted step sums."""
        if not self.sampled(self.config.local_loss):
            return
        mapping = losses if isinstance(losses, dict) else {"foundation_loss": losses}
        for name, value in mapping.items():
            count_name = name.split("_loss", maxsplit=1)[0] + "_tokens"
            count = token_counts.get(count_name)
            if count is None or value.numel() != 1:
                self._emit("unavailable", metric="local_loss", name=name,
                           reason="scalar loss and matching token count required")
                continue
            count = torch.as_tensor(count, device=value.device).detach().float().reshape(())
            raw = value.detach().float().reshape(())
            summary = torch.stack((raw, count))
            self._submit("local_micro_loss", summary, {"name": name, "micro_step": self.micro_step})
            weighted = torch.stack((torch.where(count > 0, raw * count, torch.zeros_like(raw)), count))
            if name in self.losses:
                self.losses[name].add_(weighted)
            else:
                self.losses[name] = weighted
        self.micro_step += 1

    def _submit(self, kind: str, tensor: torch.Tensor, metadata: dict) -> None:
        """Retain only owned device summaries until the step-end callback."""
        self.pending.append(({"event": kind, "step": self.step, **metadata}, tensor.detach().reshape(-1)))

    def _flush_summaries(self) -> None:
        """Pack scalar/vector summaries and perform one synchronous host copy per step."""
        if not self.pending:
            return
        device = next((value.device for _, value in self.pending if value.device.type != "cpu"),
                      self.pending[0][1].device)
        lengths = [value.numel() for _, value in self.pending]
        packed = torch.cat([value.to(device=device, dtype=torch.float32) for _, value in self.pending])
        values = packed.cpu().tolist()
        offset = 0
        for (event, _), length in zip(self.pending, lengths):
            self._consume(event, values[offset:offset + length])
            offset += length
        self.pending.clear()

    def _consume_experts(self, event: dict, values: list) -> None:
        """Decode packed expert counts into per-layer summaries and distributions."""
        global_load = event["event"] == "expert_layers"
        metadata = {key: value for key, value in event.items() if key not in ("event", "modules", "lengths")}
        offset, violations = 0, []
        for name, length in zip(event["modules"], event["lengths"]):
            counts = values[offset : offset + length - 2]
            attempted, observations = values[offset + length - 2 : offset + length]
            offset += length
            if not observations:
                self._emit("unavailable", step=event["step"], metric="expert_load", module=name,
                           scope=event["scope"], reason="no instrumented forward observation")
                continue
            if not global_load:
                self._emit("expert_load_local", **metadata, module=name, attempted_assignments=attempted, values=counts)
                continue
            total, maximum = sum(counts), max(counts, default=0)
            mean = total / len(counts) if counts else 0
            summary = {
                "max": maximum, "mean": mean, "max_vio": maximum / mean - 1 if mean else None,
                "empty_expert_fraction": sum(v == 0 for v in counts) / len(counts) if counts else None,
                "accepted_assignments": total, "attempted_assignments": attempted,
                "dropped_assignments": attempted - total,
            }
            if total:
                violations.append(maximum * len(counts) / total - 1)
            metrics = {f"moe/{name}/{key}": value for key, value in summary.items() if value is not None}
            distribution = {"counts": counts} if self.config.moe.record_distribution else {}
            self._emit("expert_load", **metadata, module=name, attempted_assignments=attempted,
                       summary=summary, metrics=metrics, **distribution)
        if violations:
            self._emit("expert_load_summary", step=event["step"], scope=event["scope"],
                       metrics={"moe/max_vio": max(violations)})

    def _consume(self, event: dict, values: list) -> None:
        """Decode one host summary and send its metrics to the output writer."""
        if event["event"] in ("expert_layers", "expert_layers_local"):
            self._consume_experts(event, values)
            return
        event = dict(event)
        if event["event"] == "local_grad_norm":
            event["values"] = values
            prefix = f"training/local_grad_norm/{event['parameter']}"
            event["metrics"] = {prefix + "/micro_mean": values[0], prefix + "/micro_max": values[1]}
        elif event["event"] == "ns_norm":
            event["values"] = values
            if values:
                event["metrics"] = {
                    "optimizer/ns_norm_mean": sum(values) / len(values),
                    "optimizer/ns_norm_max": max(values),
                    "optimizer/ns_norm_min": min(values),
                }
        elif event["event"] == "local_step_loss":
            event["loss"] = values[0] / values[1] if values[1] else None
            event["tokens"] = values[1]
            if event["loss"] is not None:
                event["metrics"] = {f"training/local_{event['name']}": event["loss"]}
        else:
            event["values"] = values
        self._emit(**event)

    def end_step(self) -> dict:
        """Finalize sampling, pack small summaries and copy them to the host once."""
        if not self.enabled:
            return {}
        if self.sampled(self.config.moe) and not self.expert_recorder.counts:
            self.unavailable("expert_load", "no instrumented MoE observation (unsupported or compiled path)")
        if self.sampled(self.config.local_loss) and not self.losses:
            self.unavailable("local_loss", "no pre-reduction loss observation on this rank")
        if self.sampled(self.config.optimizer.ns_norm) and not self.ns_calls:
            self.unavailable("ns_norm", "no instrumented Muon NS call on this rank")
        mesh = getattr(self.trainer, "mesh", None)
        groups = []
        dp_cp = getattr(mesh, "dp_cp_mesh", None)
        if dp_cp is not None:
            groups.append(dp_cp.get_group())
        if getattr(mesh, "sequence_parallel", False):
            groups.append(self.trainer.device_mesh["tp"].get_group())
        self.expert_recorder.finalize(groups, self._submit, self.config.moe.record_distribution)
        for name, values in sorted(self.losses.items()):
            self._submit("local_step_loss", values, {"name": name})
        if self.sampled(self.config.datasets):
            self._emit("datasets", scope="rank_source_before_cp", **self.dataset.snapshot())
        for name, norms in sorted(self.gradient_norms.items()):
            values = torch.stack(norms)
            self._submit("local_grad_norm", torch.stack((values.mean(), values.max())), {
                "parameter": name, "scope": "rank", "stage": "pre_reduce",
                "aggregation": "micro_batch_norm_mean_max", "micro_batches": len(norms),
            })
        if self.sampled(bool(self.config.local_grad_norm)) and not self.gradient_norms:
            self.unavailable("local_grad_norm", "no pre-reduction parameter gradient observed on this rank")
        self._flush_summaries()
        self.gradient_norms.clear()
        self.losses.clear()
        self.in_step = False
        self.forward_active = False
        return {}

    def record_flops(self, work: dict[str, float], missing: tuple[str, ...]) -> None:
        """Record the environment meter's block coverage without recalculating FLOPs."""
        if not work:
            self._emit("flops_coverage", missing_blocks=list(missing), complete=False)
        else:
            self._emit("flops_coverage", complete=True, blocks=work)

    def log_step(self, state: Any, metrics: dict) -> None:
        """Log each rank's local diagnostics; only the selected rank reports step metrics."""
        if self.rank == self.report_rank:
            self._emit("train_step", step=state.global_step, epoch=state.epoch, metrics=metrics)
        self._print_step_metrics(state.global_step)

    def state_dict(self) -> dict:
        """Persist run identity alongside cumulative meter state."""
        return {"run_id": self.run_id}

    def load_state_dict(self, state: dict) -> None:
        """Restore identity before remote sinks open."""
        run_id = state.get("run_id")
        if (
            not isinstance(run_id, str)
            or not run_id
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id)
        ):
            raise ValueError("monitor checkpoint run_id must be a nonempty safe identifier")
        self.run_id = run_id

    def close(self) -> None:
        """Release hooks and summaries, and finish optional SDK output."""
        if self.closed or not self.enabled:
            return
        self.in_step = False
        self.forward_active = False
        self.start_output()
        self.gradient_generation += 1
        for handle in self.gradient_hooks:
            handle.remove()
        self.gradient_hooks.clear()
        self.gradient_norms.clear()
        self.pending.clear()
        self.console_metrics.clear()
        self.writer.close()
        self.closed = True
