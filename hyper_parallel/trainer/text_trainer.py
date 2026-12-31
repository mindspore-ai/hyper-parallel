# Copyright 2025-2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Text Trainer assembled from the shared BaseTrainer stages."""

__all__ = ["TextTrainer"]

from collections import defaultdict
from itertools import count
from typing import Any, Dict, Iterator, Optional

import torch

from hyper_parallel.trainer.runtime.timers import get_timers
from hyper_parallel.data.batching import calculate_num_micro_batches
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.text import build_chat_template
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token
from hyper_parallel.trainer.runtime.logging import create_logger
from hyper_parallel.trainer.runtime.memory import print_device_mem_info
from hyper_parallel.trainer.runtime.memory_profiler import memory_profiler
from hyper_parallel.trainer.runtime.device import synchronize
from hyper_parallel.trainer.runtime.worker_recovery import (
    recovery_constructor,
    recovery_epoch_initialized,
    recovery_train_loop,
    recovery_train_step,
)
from hyper_parallel.trainer.base import BaseTrainer, _read_step_losses, guard_router_step
from hyper_parallel.trainer.callbacks import GarbageCollectionCallback
from hyper_parallel.data.distributed import DistributedDataLoader
from hyper_parallel.trainer.config import TrainerConfig

logger = create_logger(__name__)


class TextTrainer:
    """Compose the text training runtime from explicit BaseTrainer stages."""

    base: BaseTrainer

    @recovery_constructor
    def __init__(self, config: TrainerConfig) -> None:
        """Build the text Trainer in the same explicit order as VeOmni."""
        self.base = BaseTrainer.__new__(BaseTrainer)
        self.base.config = config

        self.base._setup()
        timers = get_timers()
        memory_profiler.reset(
            self.base.config.memory,
            global_rank=self.base.global_rank,
            tp_rank=self.base.mesh.tp_rank,
            dp_rank=self.base.mesh.dp_rank,
        )
        self.base._build_model()
        self.base._build_loss()

        # datasets
        timers("data_build").start()
        self._build_model_assets()
        self._build_data_transform()
        self.base._build_dataset()

        # dataloader
        self._build_collate_fn()
        self.base._build_dataloader()

        # get_batch
        self._build_get_batch()
        self.base.attach_model_integration_data_pipeline()
        self.base._compute_train_iters()
        timers("data_build").stop()

        self.base._build_optimizer()
        self.base.model_integration.attach_optimizer(self.base.optimizer)
        self.base._build_lr_scheduler()
        self.base._build_training_context()
        self.base._build_graph_compiler()
        self.base._init_callbacks()

    def _build_model_assets(self) -> None:
        """Build tokenizer-backed assets for text training."""
        config: TrainerConfig = self.base.config

        if config.dataset is None:
            raise ValueError("dataset must define a build target")
        template_logging = (
            config.monitor.enabled
            and config.monitor.datasets.log_first_rendered_template
        )
        assets_config = config.dataset.model_assets
        tokenizer_target = assets_config.tokenizer

        if tokenizer_target is None:
            self.base.tokenizer = None
        elif getattr(tokenizer_target, "pretrained_model_name_or_path", None):
            self.base.tokenizer = tokenizer_target.build()
        else:
            self.base.tokenizer = tokenizer_target.build(
                pretrained_model_name_or_path=config.model.pretrained_model_name_or_path,
            )

        self.base.chat_template = None

        if assets_config.chat_template is not None:
            if self.base.tokenizer is None:
                raise ValueError("dataset.model_assets.tokenizer is required for conversation data")

            if isinstance(assets_config.chat_template, str):
                self.base.chat_template = build_chat_template(
                    assets_config.chat_template,
                    self.base.tokenizer,
                    chat_template_kwargs=assets_config.chat_template_kwargs,
                    log_first_rendered_template=template_logging,
                )
            else:
                if assets_config.chat_template_kwargs or template_logging:
                    raise ValueError(
                        "dataset.model_assets chat-template options require chat_template='tokenizer'"
                    )

                self.base.chat_template = assets_config.chat_template.build(
                    tokenizer=self.base.tokenizer,
                )

        self.base.model_assets = [self.base.model_config]

        if self.base.tokenizer is not None:
            self.base.model_assets.append(self.base.tokenizer)

        if self.base.chat_template is not None:
            self.base.model_assets.append(self.base.chat_template)

    def _build_data_transform(self) -> None:
        """Build the configured text sample transform."""
        dataset_config = self.base.config.dataset

        if dataset_config is None:
            raise ValueError("dataset must define a build target")

        if dataset_config.data_transform is None:
            self.base.data_transform = None
            return

        self.base.data_transform = dataset_config.data_transform.build(
            tokenizer=self.base.tokenizer,
            chat_template=self.base.chat_template,
            model_config=self.base.model_config,
            max_seq_len=dataset_config.data_config["max_seq_len"],
        )

    def _build_collate_fn(self) -> None:
        """Build the text collator and gradient-accumulation batch count."""
        dataloader_config = self.base.config.dataloader

        if dataloader_config is None or dataloader_config.collate_fn is None:
            raise ValueError("dataloader.collate_fn must define a build target")

        training_config = self.base.config.training
        self.base.num_micro_batches = calculate_num_micro_batches(
            global_batch_size=training_config.global_batch_size,
            micro_batch_size=training_config.micro_batch_size,
            dp_world_size=self.base.mesh.dp_size,
        )
        max_seq_len = self.base.config.dataset.data_config["max_seq_len"]

        self.base.collate_fn = dataloader_config.collate_fn.build(
            mesh_context=self.base.mesh,
            max_seq_len=max_seq_len,
        )

        if isinstance(self.base.collate_fn, TextPackingCollator):
            if getattr(self.base.data_transform, "requires_token_valid_mask", False):
                # Even a row of naturally aligned documents can have a padding tail.
                if getattr(dataloader_config.collate_fn, "emit_token_valid_mask", None) is False:
                    logger.warning(
                        "The selected text transform requires a physical padding mask for KL and routing. "
                        "Overriding dataloader.collate_fn.emit_token_valid_mask=false with true."
                    )
                self.base.collate_fn.emit_token_valid_mask = True
            if dataloader_config.load_balance is not None:
                self.base.collate_fn.independent_rows = True

    def _build_get_batch(self) -> None:
        """Build the DataLoader-to-LLM batch runtime."""
        config = self.base.config

        if config.dataloader.get_batch is None:
            raise ValueError("dataloader.get_batch must define a batching runtime target")

        get_batch = config.dataloader.get_batch.build(
            mesh_context=self.base.mesh,
            dataloader_context=self.base.dataloader_context,
            device=self.base.device,
            tokenizer=self.base.tokenizer,
            data_config=getattr(config.dataset, "data_config", {}),
            pp_shared_data=bool(getattr(config.dataloader, "pp_shared_data", False)),
        )
        monitor = getattr(self.base, "monitor", None)
        if monitor is not None and monitor.enabled and hasattr(get_batch, "statistics_callback"):
            get_batch.statistics_callback = monitor.record_component
        self.base.get_batch = get_batch

    @property
    def distributed_setup(self) -> Any:
        """Return the shared distributed setup."""
        return self.base.distributed_setup

    @property
    def mesh(self) -> Any:
        """Return the shared mesh context."""
        return self.base.mesh

    @property
    def dp_cp_mesh(self) -> Any:
        """Return the shared data/context-parallel mesh."""
        return self.base.dp_cp_mesh

    def on_train_begin(self) -> None:
        """Dispatch the training-begin lifecycle hook."""
        self.base.on_train_begin()

    def on_train_end(self) -> None:
        """Dispatch the training-end lifecycle hook."""
        self.base.on_train_end()

    def on_epoch_begin(self) -> None:
        """Dispatch the epoch-begin lifecycle hook."""
        self.base.on_epoch_begin()

    def on_epoch_end(self) -> None:
        """Dispatch the epoch-end lifecycle hook."""
        self.base.on_epoch_end()

    def on_step_begin(self) -> None:
        """Dispatch the step-begin lifecycle hook."""
        self.base.on_step_begin()

    def on_micro_step_begin(self, micro_batch: dict[str, Any]) -> None:
        """Dispatch the micro-step-begin lifecycle hook.

        Args:
            micro_batch: Prepared inputs and lightweight metric metadata.
        """
        self.base.on_micro_step_begin(micro_batch)

    def on_micro_step_end(self, loss_dict: dict[str, torch.Tensor]) -> None:
        """Dispatch the micro-step-end lifecycle hook.

        Args:
            loss_dict: Named losses and metrics from the completed forward-backward step.
        """
        self.base.on_micro_step_end(loss_dict)

    def on_step_end(
            self,
            loss: Any = None,
            loss_dict: Any = None,
            grad_norm: Any = None,
    ) -> None:
        """Dispatch the step-end lifecycle hook.

        Args:
            loss: Aggregated loss for the optimizer step.
            loss_dict: Named loss values for the optimizer step.
            grad_norm: Gradient norm measured before the optimizer update.
        """
        self.base.on_step_end(
            loss=loss,
            loss_dict=loss_dict,
            grad_norm=grad_norm,
        )

    def forward_backward_step(
            self,
            data_iterator: Any,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Fetch and execute one forward-backward micro-step.

        Args:
            data_iterator: Iterator providing one raw FB batch per call.

        Returns:
            Loss tensor and named loss tensors for this FB step.
        """
        model_inputs, loss_inputs = self.base.get_batch(data_iterator)
        self.base.current_token_counts = count_loss_token(loss_inputs)
        metric_inputs = {
            **model_inputs,
            **loss_inputs,
            "token_count": self.base.current_token_counts["foundation_tokens"],
        }
        self.on_micro_step_begin(metric_inputs)
        del metric_inputs
        loss, loss_dict = self.base.forward_backward_step(model_inputs, loss_inputs)
        self.on_micro_step_end(loss_dict)

        return loss, loss_dict

    @recovery_train_step
    @guard_router_step
    def train_step(self, data_iterator: Any) -> Dict[str, float]:
        """Execute one text training step.

        Args:
            data_iterator: Iterator providing the step's micro-batches.

        Returns:
            Aggregated loss and gradient norm for the completed step.
        """
        memory_profiler.step()
        num_micro_steps = self.base.num_micro_batches
        self.base.begin_loss_step()

        self.on_step_begin()
        self.base.model_integration.begin_step(self.base.state.global_step + 1)
        synchronize()

        total_loss = 0.0
        total_loss_dict = defaultdict(int)

        if getattr(self.base.model, "_hp_pipeline_partition", None) is not None or self.base.graph_pipeline_enabled:
            batches = (self.base.get_batch(data_iterator) for _ in range(num_micro_steps))
            total_loss, total_loss_dict = self.base.pipeline_forward_backward(batches, num_micro_steps)
        else:
            compiler = getattr(self.base, "graph_compiler", None)
            deferred_losses = [] if compiler is not None and compiler.pass_config.defer_shard_reduction else None
            for micro_step in range(num_micro_steps):
                self.base.prepare_micro_step(micro_step, num_micro_steps)
                loss, loss_dict = self.forward_backward_step(
                    data_iterator,
                )

                if deferred_losses is not None:
                    deferred_losses.append((loss, loss_dict))
                    continue
                total_loss += loss.item()
                for loss_name, loss_value in loss_dict.items():
                    total_loss_dict[loss_name] += loss_value.item()
            if deferred_losses:
                total_loss, total_loss_dict = _read_step_losses(deferred_losses)

        total_loss, grad_norm = self.base.prepare_optimizer_step(total_loss, total_loss_dict)
        self.base.step_optimizers_and_schedulers()

        # Checkpoint and logging callbacks observe the number of completed
        # optimizer updates.
        self.base.state.global_step += 1
        grad_norm_value = float(grad_norm)
        self.base._end_model_integration_step(  # pylint: disable=protected-access
            {"loss": total_loss, "grad_norm": grad_norm_value}
        )
        self.on_step_end(
            loss=total_loss,
            loss_dict=total_loss_dict,
            grad_norm=grad_norm_value,
        )

        return {
            "loss": total_loss,
            "grad_norm": grad_norm_value,
        }

    @recovery_epoch_initialized
    def _create_data_iterator(self) -> Optional[Iterator[Any]]:
        """Construct the native iterator before consuming this epoch's data."""
        loader = self.base.train_dataloader
        return iter(loader) if loader is not None else None

    def _train_epoch(self, epoch: int, balanced_loader: bool) -> bool:
        """Report whether the loader ran out or a full ordinary epoch completed."""
        data_iterator = self._create_data_iterator()
        start_step = self.base.state.global_step - epoch * self.base.train_steps
        train_steps = min(self.base.train_steps, self.base.train_iters - epoch * self.base.train_steps)

        if balanced_loader:
            start_step = 0
            train_steps = self.base.train_iters - self.base.state.global_step

        for _ in range(start_step, train_steps):
            try:
                self.train_step(data_iterator)
            except StopIteration:
                # A batch fetch may fail between graph calls, before the next step can reset state.
                compiler = getattr(self.base, "graph_compiler", None)
                if compiler is not None:
                    compiler.discard_step()
                if balanced_loader:
                    optimizers = self.base.optimizer
                    for optimizer in optimizers if isinstance(optimizers, list) else [optimizers]:
                        optimizer.zero_grad()

                logger.info(
                    "epoch:%s Dataloader finished with drop_last %s", epoch, self.base.config.dataloader.drop_last
                )
                return True

        return (
            not balanced_loader
            and self.base.state.global_step >= (epoch + 1) * self.base.train_steps
            and not self.base.train_steps_is_fallback
        )

    @recovery_train_loop
    @GarbageCollectionCallback.manage_gc
    def train(self) -> None:
        """Run the configured global optimizer steps by Dataset epoch."""
        try:
            self.on_train_begin()
            logger.info(
                "Rank%s Start training. Global step: %s. Train iters: %s. Start epoch: %s. Train epochs: %s.",
                self.base.local_rank,
                self.base.state.global_step,
                self.base.train_iters,
                self.base.state.epoch,
                self.base.train_epochs,
            )

            train_dataloader = self.base.train_dataloader
            balanced_loader = isinstance(train_dataloader, DistributedDataLoader)
            start_epoch = self.base.state.epoch
            epochs = count(start_epoch) if balanced_loader else range(start_epoch, self.base.train_epochs)
            for epoch in epochs:
                if self.base.state.global_step >= self.base.train_iters:
                    break

                # The first collective iterator may hold a restored checkpoint cursor.
                if train_dataloader is not None and (not balanced_loader or epoch != start_epoch):
                    train_dataloader.set_epoch(epoch)

                self.base.state.epoch = epoch
                self.on_epoch_begin()
                epoch_start_step = self.base.state.global_step
                epoch_completed = self._train_epoch(epoch, balanced_loader)

                if balanced_loader and epoch != start_epoch and self.base.state.global_step == epoch_start_step:
                    raise ValueError("Offline source epoch cannot provide one complete optimizer step")

                if epoch_completed:
                    self.on_epoch_end()
                    self.base.state.epoch = epoch + 1
                print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")

                if self.base.state.global_step >= self.base.train_iters:
                    break

            memory_profiler.stop()
            self.on_train_end()

        except BaseException:
            try:
                memory_profiler.stop()
            # Snapshot export must preserve the training error even if interrupted.
            except BaseException:  # pylint: disable=broad-exception-caught
                logger.exception("Failed to save memory snapshot after training error.")
            finally:
                self.base.abort_profilers()
                if getattr(self.base, "monitor", None) is not None:
                    self.base.monitor.close()
            raise

        if isinstance(getattr(train_dataloader, "source_dataloader", train_dataloader), DistributedDataLoader):
            try:
                train_dataloader.wait_for_prefetch()
            finally:
                train_dataloader.close()

        synchronize()
        self.base.destroy_distributed()
