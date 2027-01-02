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
"""Public API contract snapshots locked before the auto_models migration.

Per the migration plan, the symbols recorded here must keep their names,
``inspect.signature``, dataclass field order/defaults and ``__all__`` across
the directory refactoring. These tests intentionally import the current
(pre-migration) module paths; the same commit that moves a production file
must update the import here, with no signature/field change.
"""
import dataclasses
import inspect
import unittest

from hyper_parallel.components import optim
from hyper_parallel.components.optim import mixed_precision_optimizer
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.distributed import ShardingPlanner, ShardingTemplate
from hyper_parallel.distributed.plan import ShardingPlan
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.trainer import config as trainer_config
from hyper_parallel.trainer.config import AcceleratorConfig, CompileConfig


def _field_snapshot(cls):
    """Return ``[(name, default_repr), ...]`` for a dataclass.

    Value defaults are recorded by ``repr``; factory defaults are recorded as
    ``repr`` of one produced value (deterministic for dict/list/placement
    factories used by the sharding configs).
    """
    snapshot = []
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            snapshot.append((f.name, repr(f.default)))
        elif f.default_factory is not dataclasses.MISSING:  # pylint: disable=comparison-with-callable
            snapshot.append((f.name, "<factory> " + repr(f.default_factory())))
        else:
            snapshot.append((f.name, "<required>"))
    return snapshot


class TestShardingConfigContracts(unittest.TestCase):
    """Sharding spec/plan/template dataclass field snapshots."""

    def test_module_sharding_spec_fields(self):
        """ModuleShardingSpec field order and defaults stay unchanged.

        Feature: Public API contracts.
        Description: ModuleShardingSpec field order and defaults stay unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            _field_snapshot(ModuleShardingSpec),
            [
                ("params", "None"),
                ("in_src", "None"),
                ("in_dst", "None"),
                ("out_src", "None"),
                ("out_dst", "None"),
                ("out_names", "None"),
                ("tp_divide_attrs", "None"),
                ("_tp_local_attr_plan", "None"),
                ("_deferred_bias_params", "()"),
                ("is_boundary", "True"),
                ("region_dispatch", "None"),
                ("inner_target", "None"),
                ("inner_wrapper", "None"),
                ("inner_out_src", "None"),
                ("local_compute_fn", "None"),
                ("_is_terminal", "False"),
                ("_needs_cp_attn", "False"),
                ("_resolved_inner_wrapper", "None"),
                ("_resolved_inner_target", "None"),
                ("_ep_stack", "<factory> {}"),
                ("_ep_size", "0"),
            ],
        )

    def test_sharding_plan_fields(self):
        """Check ShardingPlan field order and defaults.

        Feature: Public API contracts.
        Description: The sharding plan includes the vocabulary parallel degree.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            _field_snapshot(ShardingPlan),
            [
                ("modules", "<factory> {}"),
                ("sequence_parallel", "True"),
                ("loss_parallel", "False"),
                ("special_handlers", "<factory> {}"),
                ("mesh_dim_names", "()"),
                ("tied_pairs", "<factory> []"),
                ("parallel_modules", "<factory> {}"),
                ("owned_parameter_names", "<factory> set()"),
                ("parameter_aliases", "<factory> []"),
                ("vp_size", "1"),
            ],
        )

    def test_sharding_template_fields(self):
        """ShardingTemplate field order and defaults stay unchanged.

        Feature: Public API contracts.
        Description: ShardingTemplate field order and defaults stay unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            _field_snapshot(ShardingTemplate),
            [
                ("colwise_placement", "<factory> Shard(dim=0)"),
                ("rowwise_placement", "<factory> Shard(dim=1)"),
                ("norm_placement", "<factory> Replicate()"),
                ("moe_expert_placement", "<factory> Shard(dim=0)"),
                ("sp_in_src", "<factory> {}"),
                ("sp_in_dst", "<factory> {}"),
                ("sp_out_src", "None"),
                ("sp_out_dst", "None"),
                ("nosp_in_src", "<factory> {}"),
                ("nosp_in_dst", "<factory> {}"),
                ("nosp_out_src", "None"),
                ("nosp_out_dst", "None"),
                ("region_dispatch", "None"),
                ("needs_cp_attn", "False"),
            ],
        )

    def test_sharding_planner_signature(self):
        """ShardingPlanner constructor signature stays unchanged.

        Feature: Public API contracts.
        Description: ShardingPlanner constructor signature stays unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            str(inspect.signature(ShardingPlanner.__init__)),
            "(self, plan_overrides: Optional[Dict[str, "
            "hyper_parallel.distributed.recipe_spec."
            "ModuleShardingSpec]] = None, *, derive: bool = True, "
            "allow_uncovered_params: bool = False) -> None",
        )


class TestTrainerConfigContracts(unittest.TestCase):
    """Trainer-facing config dataclass field snapshots."""

    def test_accelerator_config_fields(self):
        """Check AcceleratorConfig field order and defaults.

        Feature: Public API contracts.
        Description: The accelerator config includes the vocabulary parallel degree and expert parallel settings.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            _field_snapshot(AcceleratorConfig),
            [
                ("tp_size", "1"),
                ("cp_size", "1"),
                ("ep_size", "1"),
                ("pp_size", "1"),
                ("sequence_parallel", "False"),
                ("loss_parallel", "False"),
                (
                    "encoder_parallel",
                    "<factory> EncoderParallelConfig(enabled=False, encoder_cp_size=1, "
                    "packed_attention=False, projector_mode='leader', overlap=False, "
                    "balance_cost='attention', vision=None, audio=None)",
                ),
                ("vp_size", "1"),
                (
                    "ep_config",
                    "<factory> ExpertParallelConfig(megakernel=False, moonep=False, overlap_shared_expert=True, "
                    "dispatch_mode='push', initial_capacity_factor=None, capacity_growth_factor=None, "
                    "moonep_replica_capacity=None)",
                ),
            ],
        )

    def test_compile_config_fields(self):
        """
        Feature: Dynamic joint-graph training.
        Description: CompileConfig field order and defaults stay unchanged.
        Expectation: Losses, gradients and public contracts remain correct.
        """
        self.assertEqual(
            _field_snapshot(CompileConfig),
            [
                ("enabled", "False"),
                ("use_joint_graph", "False"),
                ("mode", "'default'"),
                ("fullgraph", "False"),
                ("dynamic", "False"),
                ("backend", "None"),
                ("options", "None"),
                ("dynamo_cache_size_limit", "256"),
                ("fsdp_allgather_prefetch", "True"),
                ("fsdp_overlap_grad_reduce", "True"),
                ("max_in_flight_gb", "0.25"),
                ("dvm", "False"),
                ("aclgraph_mode", "'off'"),
                ("aclgraph_max_capture_regions", "0"),
                ("aclgraph_min_capture_nodes", "0"),
                ("aclgraph_max_tensor_mib", "0"),
                ("fuse_wgrad_accumulation", "False"),
            ],
        )

    def test_low_precision_config_fields(self):
        """LowPrecisionConfig field order and defaults stay unchanged.

        Feature: Public API contracts.
        Description: LowPrecisionConfig field order and defaults stay unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            _field_snapshot(LowPrecisionConfig),
            [
                ("enabled", "False"),
                ("format", "'mxfp8_e4m3'"),
                ("scaling", "'mx_block'"),
                ("dtype_schemes", "<factory> {}"),
                ("default_dtype_scheme", "None"),
            ],
        )

    def test_trainer_config_module_all(self):
        """Check the public configuration exports.

        Feature: Trainer configuration exports.
        Description: Inspect the public configuration class list.
        Expectation: Public exports include memory, profiling and stress detection configurations.
        """
        self.assertEqual(
            trainer_config.__all__,
            [
                "AcceleratorConfig",
                "ActivationCheckpointConfig",
                "FullCheckpointConfig",
                "FullExcludeRegionConfig",
                "ModelModuleSpec",
                "ModuleRegionSpec",
                "SelectiveCheckpointConfig",
                "CompileConfig",
                "DataLoaderConfig",
                "DatasetConfig",
                "DebugConfig",
                "DryRunConfig",
                "FSDP2Config",
                "MemoryConfig",
                "MonitorConfig",
                "MixedPrecisionConfig",
                "ModelIntegrationConfig",
                "OptimizerConfig",
                "OptimizerSwapConfig",
                "ReplicaDedupConfig",
                "ProfilingAnalysisConfig",
                "ProfilingConfig",
                "StressDetectConfig",
                "OpStressDetectConfig",
                "ModelStressDetectConfig",
                "ReplaceAction",
                "Target",
                "TrainerConfig",
                "TrainingConfig",
                "save_configs",
                "CheckpointingConfig",
            ],
        )


class TestOptimizerContracts(unittest.TestCase):
    """Optimizer wrapper constructor signature snapshots."""

    def test_optimizer_wrapper_signatures(self):
        """AdamW/Muon/MixedPrecisionOptimizer/MultiLRScheduler signatures stay unchanged.

        Feature: Public API contracts.
        Description: AdamW/Muon/MixedPrecisionOptimizer/MultiLRScheduler signatures stay unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            str(inspect.signature(optim.AdamW.__init__)),
            "(self, adamw_config: dict, model: torch.nn.modules.module.Module, "
            "no_decay_params: Optional[List[str]] = None, "
            "excluded_param_ids: Optional[Sequence[int]] = None) -> None",
        )
        self.assertEqual(
            str(inspect.signature(optim.Muon.__init__)),
            "(self, muon_config: dict, adamw_config: dict, "
            "model: torch.nn.modules.module.Module, "
            "extra_adamw_name_keywords: Optional[List[str]] = None, "
            "no_decay_params: Optional[List[str]] = None, "
            "excluded_param_ids: Optional[Sequence[int]] = None) -> None",
        )
        self.assertEqual(
            str(inspect.signature(optim.MixedPrecisionOptimizer.__init__)),
            "(self, optimizer: hyper_parallel.core.optimizer.optimizer.ChainedOptimizer, "
            "model: torch.nn.modules.module.Module) -> None",
        )
        self.assertEqual(
            str(inspect.signature(optim.Float16OptimizerWithFloat16Params.__init__)),
            "(self, optimizer: hyper_parallel.core.optimizer.optimizer.ChainedOptimizer, "
            "model: torch.nn.modules.module.Module) -> None",
        )
        self.assertEqual(
            str(inspect.signature(optim.MultiLRScheduler.__init__)),
            "(self, optimizer: Any, lr_decay_style: str, train_iters: int, "
            "lr_config: dict) -> None",
        )

    def test_optimizer_module_all(self):
        """optim package and mixed_precision_optimizer ``__all__`` stay unchanged.

        Feature: Public API contracts.
        Description: optim package and mixed_precision_optimizer ``__all__`` stay unchanged.
        Expectation: Public signatures, fields and exports match their snapshots.
        """
        self.assertEqual(
            optim.__all__,
            [
                "AdamW",
                "Float16OptimizerWithFloat16Params",
                "MixedPrecisionOptimizer",
                "Muon",
                "Sinkhorn",
                "MultiLRScheduler",
                "get_adamw_param_groups",
                "get_parameter_names",
                "split_muon_adamw_params",
            ],
        )
        self.assertEqual(
            mixed_precision_optimizer.__all__,
            [
                "FP32_MAIN_PARAM_STATE_KEY",
                "Float16OptimizerWithFloat16Params",
                "MIXED_PRECISION_OPTIMIZER_STATE_KEY",
                "MixedPrecisionOptimizer",
            ],
        )


if __name__ == "__main__":
    unittest.main()
