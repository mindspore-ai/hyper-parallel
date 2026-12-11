import torch
import os
import json
import random
from itertools import combinations
from peft import LoraConfig, inject_adapter_in_model


from wall_wm.model.vga.pipeline.config import ModelConfig
from wall_wm.model.vga.modeling.wan_video import WanVideoPipeline
from wall_wm.utils.io import load_state_dict
from wall_wm.model.vga.data_utils import build_prompt_from_data
from wall_wm.distributed import get_sp_world_size
from wall_wm.utils.constant import PHYSICAL_VIEW_IDS
from wall_wm.utils.constant import VIEW_SLOT_KEYS, get_view_slot_keys

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def safe_print(*args, **kwargs):
    """Safe print function, only prints in main process (for scenarios where accelerator is unavailable)"""
    try:
        import torch.distributed as dist

        if dist.is_initialized():
            if dist.get_rank() == 0:
                print(*args, **kwargs)
        else:
            # If distributed not initialized, print directly
            print(*args, **kwargs)
    except Exception:
        # If error occurs, print directly
        print(*args, **kwargs)


class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self

    def convert_to_mix_precision(self):
        pass

    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules

    def trainable_param_names(self):
        trainable_param_names = list(
            filter(
                lambda named_param: named_param[1].requires_grad,
                self.named_parameters(),
            )
        )
        trainable_param_names = set(
            [named_param[0] for named_param in trainable_param_names]
        )
        return trainable_param_names

    def add_lora_to_model(
        self, model, target_modules, lora_rank, lora_alpha=None, upcast_dtype=None
    ):
        if lora_alpha is None:
            lora_alpha = lora_rank
        lora_config = LoraConfig(
            r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules
        )
        model = inject_adapter_in_model(lora_config, model)
        if upcast_dtype is not None:
            for param in model.parameters():
                if param.requires_grad:
                    param.data = param.to(upcast_dtype)
        return model

    def mapping_lora_state_dict(self, state_dict):
        new_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key or "lora_B.weight" in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight").replace(
                    "lora_B.weight", "lora_B.default.weight"
                )
                new_state_dict[new_key] = value
            elif "lora_A.default.weight" in key or "lora_B.default.weight" in key:
                new_state_dict[key] = value
        return new_state_dict

    def export_trainable_state_dict(self, state_dict):
        trainable_param_names = self.trainable_param_names()
        return {
            name: param
            for name, param in state_dict.items()
            if name in trainable_param_names
        }

    def transfer_data_to_device(self, data, device, torch_float_dtype=None):
        for key in data:
            if isinstance(data[key], torch.Tensor):
                data[key] = data[key].to(device)
                if torch_float_dtype is not None and data[key].dtype in [
                    torch.float,
                    torch.float16,
                    torch.bfloat16,
                ]:
                    data[key] = data[key].to(torch_float_dtype)
        return data

    def parse_model_configs(
        self, model_paths, model_id_with_origin_paths, enable_fp8_training=False
    ):
        offload_dtype = torch.float8_e4m3fn if enable_fp8_training else None
        model_configs = []
        if model_paths is not None:
            # Supports two formats: JSON array or single path string
            try:
                model_paths = json.loads(model_paths)
            except json.JSONDecodeError:
                # If not JSON format, treat as single path
                model_paths = [model_paths]
            model_configs += [
                ModelConfig(path=path, offload_dtype=offload_dtype)
                for path in model_paths
            ]
        if model_id_with_origin_paths is not None:
            if isinstance(model_id_with_origin_paths, str):
                model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            model_configs += [
                ModelConfig(
                    model_id=i.split(":")[0],
                    origin_file_pattern=i.split(":")[1],
                    offload_dtype=offload_dtype,
                )
                for i in model_id_with_origin_paths
            ]
        return model_configs

    def switch_pipe_to_training_mode(
        self,
        pipe,
        trainable_models,
        lora_base_model,
        lora_target_modules,
        lora_rank,
        lora_checkpoint=None,
        enable_fp8_training=False,
    ):
        # Scheduler
        pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze untrainable models
        pipe.freeze_except(
            []
            if trainable_models is None
            else (
                trainable_models.split(",")
                if isinstance(trainable_models, str)
                else list(trainable_models)
            )
        )

        # Enable FP8 if pipeline supports
        if enable_fp8_training and hasattr(pipe, "_enable_fp8_lora_training"):
            pipe._enable_fp8_lora_training(torch.float8_e4m3fn)

        # Add LoRA to the base models
        if lora_base_model is not None:
            model = self.add_lora_to_model(
                getattr(pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank,
                upcast_dtype=pipe.torch_dtype,
            )
            if lora_checkpoint is not None:
                state_dict = load_state_dict(lora_checkpoint)
                state_dict = self.mapping_lora_state_dict(state_dict)
                load_result = model.load_state_dict(state_dict, strict=False)
                print(
                    f"LoRA checkpoint loaded: {lora_checkpoint}, total {len(state_dict)} keys"
                )
                if len(load_result[1]) > 0:
                    print(
                        f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}"
                    )
            setattr(pipe, lora_base_model, model)


class WanTrainingModule(DiffusionTrainingModule):
    """WanVideo training module; parameters come from the typed cfg.model."""

    _DMUON_BLOCKED_NAME_PARTS = (
        "abs_time_pe",
        "embed_tokens",
        "lm_head",
        "patch_embedding",
        "visual.patch_embed",
        "conv1d",
    )
    _DMUON_SHARDED_ADAMW_NAME_PARTS = (
        "embed_tokens",
        "lm_head",
    )

    @classmethod
    def _is_dmuon_target_param(cls, name: str, param) -> bool:
        if not param.requires_grad:
            return False
        if param.ndim != 2 or not name.endswith(".weight"):
            return False
        return not any(excluded in name for excluded in cls._DMUON_BLOCKED_NAME_PARTS)

    @staticmethod
    def _is_dmuon_trainable_param(name: str, param) -> bool:
        del name
        return bool(param.requires_grad)

    @classmethod
    def _pure_dmuon_route_hint(cls, name: str, param):
        if not param.requires_grad:
            return None
        if cls._is_dmuon_target_param(name, param):
            return "muon"
        if param.ndim >= 2 and any(
            part in name for part in cls._DMUON_SHARDED_ADAMW_NAME_PARTS
        ):
            return "sharded_adamw"
        return "adamw"

    def convert_to_fsdp(
        self,
        *,
        mesh,
        mp_policy,
        offload_policy=None,
        reshard_after_forward: bool = True,
        use_dmuon: bool = False,
        dmuon_owner_kwargs=None,
    ):
        """Wrap model with FSDP2; optionally layer DMuon dedicated ownership.

        Per-module device placement: each sub-module is moved to GPU
        individually right before its ``fully_shard()`` call.  After sharding,
        only 1/world_size of each module's params remain on each GPU, so the
        next module can be moved without exceeding GPU memory.  This avoids
        the OOM that occurs when loading the entire 14B model onto one GPU.

        When ``use_dmuon=True`` (DMuon path), ``dedicate_params()``
        is called on the CPU model BEFORE any ``fully_shard()`` — it marks
        projection/FFN weights for dedicated ownership (one rank owns the
        full parameter, runs Newton-Schulz locally). For plain AdamW on VGA,
        pass ``use_dmuon=False`` (default) — every param becomes
        a pure FSDP2 DTensor.

        ``mesh`` and ``mp_policy`` are required and must be produced by
        ``FSDPStrategy._build_fsdp2_layout``. They are not defaulted here so
        a strategy-side regression (e.g. None leaking through) fails loudly
        instead of silently substituting a 1D world-size bf16 layout.

        The root ``fully_shard(self)`` call shards remaining trainable params
        that are not already covered by DiT-block/action-transformer FSDP
        groups. Frozen modules (VAE, text encoder, image encoder) are ignored
        by root FSDP and moved to GPU last as replicated bf16 modules.

        """
        import torch.distributed as dist
        from torch.distributed.fsdp import fully_shard
        from wall_wm.model.vga.modeling.wan_dit import DiTBlock

        local_rank = dist.get_rank() % torch.cuda.device_count()
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        world_size = dist.get_world_size()
        dp_mesh = mesh  # keep the local name used by dedicate_params below
        tag = "FSDP2 + DMuon" if use_dmuon else "FSDP2"
        safe_print(
            f"[{tag}] world_size={world_size} reshard_after_forward="
            f"{reshard_after_forward} cpu_offload={offload_policy is not None}"
        )

        # Update pipe.device so pipeline units place tensors on correct device.
        if hasattr(self, "pipe"):
            self.pipe.device = device

        # FSDP2 doesn't support scalar (0-dim) params — reshape to 1D
        for name, param in list(self.named_parameters()):
            if param.dim() == 0:
                parts = name.rsplit(".", 1)
                parent = self.get_submodule(parts[0]) if len(parts) == 2 else self
                setattr(
                    parent,
                    parts[-1],
                    torch.nn.Parameter(
                        param.data.unsqueeze(0), requires_grad=param.requires_grad
                    ),
                )

        # Upcast all trainable params to fp32 as master weights.
        for name, param in self.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

        # --- DMuon: dedicate projection/FFN params BEFORE any fully_shard() ---
        if use_dmuon:
            import dmuon
            from wall_wm.trainer.optimizer.dmuon.utils import dmuon_dedicate_mesh_args

            dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(dp_mesh)

            assignment = dmuon.dedicate_params(
                self,
                dmuon_mesh,
                predicate=self._is_dmuon_target_param,
                compute_dtype=torch.bfloat16,
                reshard_after_forward=reshard_after_forward,
                **dmuon_mesh_kwargs,
                **(dmuon_owner_kwargs or {}),
            )
            safe_print(f"[{tag}] dedicate_params: {len(assignment)} params assigned")

        ignored_params = {
            param for param in self.parameters() if not param.requires_grad
        }
        if ignored_params:
            ignored_numel = sum(param.numel() for param in ignored_params)
            safe_print(
                f"[FSDP2] ignoring {len(ignored_params)} frozen params "
                f"({ignored_numel:,} elements)"
            )

        # --- Phase 1: shard each DiT block one-by-one ---
        # Move block to GPU → fully_shard (shards to 1/N) → next block.
        # Peak GPU usage ≈ 1 full block + sharded previous blocks.
        if hasattr(self, "pipe") and hasattr(self.pipe, "dit"):
            dit = self.pipe.dit
            for name, child in list(dit.named_children()):
                if name == "blocks":
                    for idx, block in enumerate(child):
                        if isinstance(block, DiTBlock):
                            block.to(device)
                            fully_shard(
                                block,
                                mesh=dp_mesh,
                                mp_policy=mp_policy,
                                reshard_after_forward=reshard_after_forward,
                                offload_policy=offload_policy,
                                ignored_params=ignored_params,
                            )
                            safe_print(f"[FSDP2] fully_shard pipe.dit.blocks.{idx}")
                    # Remaining DiT-level params (head, embeddings, etc.) are
                    # intentionally left as fp32 master weights for root FSDP.

        torch.cuda.empty_cache()

        # --- Phase 2: shard action transformer ---
        if (
            hasattr(self, "pipe")
            and hasattr(self.pipe, "action_transformer")
            and self.pipe.action_transformer is not None
        ):
            safe_print("[FSDP2] sharding pipe.action_transformer...")
            self.pipe.action_transformer.to(device)
            fully_shard(
                self.pipe.action_transformer,
                mesh=dp_mesh,
                mp_policy=mp_policy,
                reshard_after_forward=reshard_after_forward,
                offload_policy=offload_policy,
                ignored_params=ignored_params,
            )
            safe_print("[FSDP2] fully_shard pipe.action_transformer")

        torch.cuda.empty_cache()

        # --- Phase 3: move frozen modules to GPU in bf16 (not sharded) ---
        # Frozen modules are NOT sharded — they stay replicated on each rank.
        if hasattr(self, "pipe"):
            for attr in ("vae", "text_encoder", "image_encoder"):
                mod = getattr(self.pipe, attr, None)
                if mod is not None:
                    mod.to(device=device, dtype=torch.bfloat16)

        # Move any remaining params/buffers to GPU
        for p in self.parameters():
            if p.device.type != "cuda":
                p.data = p.data.to(device)
        for b in self.buffers():
            if b.device.type != "cuda":
                b.data = b.data.to(device)

        # --- Phase 4: shard the root module ---
        # Bottom-up FSDP2 still needs a root `fully_shard(self, ...)` so all
        # nested FSDP states share one root state/comm context. Parameters
        # already assigned to child groups are skipped by FSDP2; frozen params
        # remain replicated through ignored_params.
        fully_shard(
            self,
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=None,
            offload_policy=offload_policy,
            ignored_params=ignored_params,
        )
        self._wallx_fsdp2_root_wrapped = True
        safe_print("[FSDP2] fully_shard root module")

        torch.cuda.empty_cache()

        # Store mesh for downstream use (checkpoint, optimizer)
        self._dp_mesh = dp_mesh

        safe_print(f"[{tag}] setup complete")
        return self

    def convert_to_dmuon(
        self, *, mesh, reshard_after_forward: bool = False, dmuon_owner_kwargs=None
    ):
        """Install pure DMuon ownership without FSDP2 ``fully_shard``."""
        import torch.distributed as dist

        import dmuon
        from wall_wm.trainer.optimizer.dmuon.utils import dmuon_dedicate_mesh_args

        if torch.cuda.is_available():
            local_rank = (
                dist.get_rank() % torch.cuda.device_count()
                if dist.is_available() and dist.is_initialized()
                else torch.cuda.current_device()
            )
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        if hasattr(self, "pipe"):
            self.pipe.device = device

        trainable_count = sum(1 for _, p in self.named_parameters() if p.requires_grad)

        # DMuon keeps fp32 master weights for dedicated params.
        for param in self.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

        dmuon_mesh, dmuon_mesh_kwargs = dmuon_dedicate_mesh_args(mesh)
        assignment = dmuon.dedicate_params(
            self,
            dmuon_mesh,
            predicate=self._is_dmuon_trainable_param,
            route_hint_fn=self._pure_dmuon_route_hint,
            hook_boundary_strict=False,
            compute_dtype=torch.bfloat16,
            reshard_after_forward=reshard_after_forward,
            **dmuon_mesh_kwargs,
            **(dmuon_owner_kwargs or {}),
        )
        safe_print(
            "[Wan Pure DMuon] dedicate_params: "
            f"{len(assignment)}/{trainable_count} trainable params assigned "
            f"(reshard_after_forward={reshard_after_forward})"
        )
        if len(assignment) != trainable_count:
            safe_print(
                "[Wan Pure DMuon] WARNING: only "
                f"{len(assignment)}/{trainable_count} trainable params were assigned"
            )

        if hasattr(self, "pipe"):
            for attr in ("vae", "text_encoder", "image_encoder"):
                mod = getattr(self.pipe, attr, None)
                if mod is not None:
                    mod.to(device=device, dtype=torch.bfloat16)

        for param in self.parameters():
            if param.device != device:
                param.data = param.data.to(device)
        for buffer in self.buffers():
            if buffer.device != device:
                buffer.data = buffer.data.to(device)

        self._dp_mesh = mesh
        safe_print("[Wan Pure DMuon] setup complete")
        return self

    # WanVideoPipeline parameters
    _PIPE_PARAMS = [
        ("enable_action", True),
        ("action_dim", 14),
        ("action_loss_weight", 1.0),
        ("video_loss_weight", 1.0),
        ("video_loss_weight_start_step", 15000),
        ("ignore_video_loss", False),
        ("constraint_loss_weight", 0.0),
        ("use_qwen25", False),
        ("qwen25_path", None),
        ("use_qwen35", False),
        ("qwen35_path", None),
        ("qwen_proj_out_dim", 4096),
        ("qwen25_cascade_t5", False),
        ("qwen35_cascade_t5", False),
        ("qwen35_system_prompt", None),
        ("print_qwen_output", False),
        ("separate_flow_matching", False),
        ("action_batch_size", 1),
        ("action_timestep_mapping", None),
        ("video_early_stop_for_action", True),
        ("video_train_anchors", None),
        ("video_train_anchor_inference_steps", 50),
        ("video_train_window", 20),
        ("num_views", 3),
        ("use_sightcone_matching", False),
        ("cross_view_masking_prob", 0.0),
        ("cross_view_masking_condition_prob", 0.0),
        ("cross_view_masking_max_len", 5),
        ("mask_region_loss_weight", 1.0),
        ("share_state_action_encoder", True),
        ("local_alignment_pe", False),
        ("state_attn", False),
        ("view_as_tokens", False),
        ("action_pred_type", "v_pred"),
        ("second_head_loss_weight", 1.0),
        ("dct_loss_weight", 0.0),
        ("action_as_condition", False),
        ("action_tokenizer_ckpt_path", None),
        ("view_attn_block_interval", 1),
        ("action_transformer_dim", None),
        ("scheduler_shift", 5.0),
        ("timestep_sample_mode", "uniform"),
        ("action_beta_alpha", 1.0),
        ("action_beta_beta", 3.0),
        ("enable_action_training_weight", False),
        ("sync_action_denoising", False),
        ("skip_vae_decode", False),
        ("init_action_from_dit", False),
        ("init_cross_attn_q_from_dit", False),
        ("zero_init_cross_attn_o", False),
        ("zero_init_action_output", False),
        ("vga_post_training", False),
        ("vga_post_action_updates_per_video", 1),
        ("detach_video_features", True),
    ]

    # Instance attributes: (args attribute name, default value, target attribute name)
    _INSTANCE_ATTRS = [
        ("use_gradient_checkpointing", False, None),
        ("use_gradient_checkpointing_offload", False, None),
        ("max_timestep_boundary", 1.0, None),
        ("min_timestep_boundary", 0.0, None),
        ("enable_action", True, None),
        ("only_train_view_attention", False, None),
        ("multi_views", False, None),
        ("event_level", False, None),
        (
            "view_keep_all_prob",
            1.0,
            None,
        ),  # Random view dropout: with this probability keep all views, otherwise a random subset
        ("fixed_resolution", False, None),
        ("height", None, "target_height"),
        ("width", None, "target_width"),
        ("use_qwen25", False, None),
        ("qwen25_path", None, None),
        ("use_qwen35", False, None),
        ("qwen35_path", None, None),
        ("qwen_proj_out_dim", 4096, None),
        ("qwen25_cascade_t5", False, None),
        ("qwen35_cascade_t5", False, None),
        ("qwen35_system_prompt", None, None),
        ("print_qwen_output", False, None),
        ("prompt_template", None, None),
        ("qwen25_prompt_template", None, None),
        ("prompt_priority_order", None, None),
        ("action_as_condition", False, None),
        ("action_tokenizer_ckpt_path", None, None),
        ("physical_view_ids", None, None),
        ("use_sightcone_matching", False, None),
        ("cross_view_masking_prob", 0.0, None),
        ("cross_view_masking_condition_prob", 0.0, None),
        ("cross_view_masking_max_len", 5, None),
    ]

    def __init__(
        self,
        model_config,
        *,
        distributed_config=None,
        image_history_length: int = 1,
        obs_history_stride: int = 0,
        event_level: bool = False,
    ):
        super().__init__()

        # Automatically set instance attributes from model_config
        for attr, default, target in self._INSTANCE_ATTRS:
            if attr in (
                "use_gradient_checkpointing",
                "use_gradient_checkpointing_offload",
            ):
                # These live in distributed_config
                val = (
                    getattr(distributed_config, attr, default)
                    if distributed_config
                    else default
                )
            elif attr == "event_level":
                val = event_level
            else:
                val = getattr(model_config, attr, default)
            setattr(self, target or attr, val)

        self.image_history_length = image_history_length
        self.obs_history_stride = obs_history_stride

        if self.physical_view_ids is None:
            self.physical_view_ids = PHYSICAL_VIEW_IDS
        elif not isinstance(self.physical_view_ids, dict):
            raise ValueError(
                f"physical_view_ids must be dict[str,int], got {type(self.physical_view_ids)}"
            )
        else:
            self.physical_view_ids = {
                str(k): int(v) for k, v in self.physical_view_ids.items()
            }

        # Process extra_inputs
        extra_inputs = getattr(model_config, "extra_inputs", None)
        self.extra_inputs = (
            extra_inputs.split(",")
            if isinstance(extra_inputs, str)
            else (extra_inputs or [])
        )

        # Parse action_video_block_mapping
        mapping = getattr(model_config, "action_video_block_mapping", None)
        if isinstance(mapping, str):
            mapping = [int(x.strip()) for x in mapping.split(",")]

        # Build Pipeline kwargs
        model_configs = self.parse_model_configs(
            None, model_config.model_id_with_origin_paths, enable_fp8_training=False
        )

        text_feature_cache_path = getattr(model_config, "text_feature_cache_path", None)
        skip_text_encoder = bool(text_feature_cache_path)
        if skip_text_encoder:
            model_configs = [
                c
                for c in model_configs
                if not (c.origin_file_pattern and "t5" in c.origin_file_pattern.lower())
            ]

        pipe_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device": "cpu",
            "model_configs": model_configs,
            "action_video_block_mapping": mapping,
            "skip_text_encoder": skip_text_encoder,
        }
        for attr, default in self._PIPE_PARAMS:
            pipe_kwargs[attr] = getattr(model_config, attr, default)

        self.pipe = WanVideoPipeline.from_pretrained(**pipe_kwargs)

        if text_feature_cache_path:
            self.pipe.prompter.load_text_feature_cache(text_feature_cache_path)

        # Local variables for checkpoint loading
        model_paths = getattr(model_config, "model_paths", None)
        trainable_models = getattr(model_config, "trainable_models", None)
        lora_base_model = getattr(model_config, "lora_base_model", None)
        lora_target_modules = getattr(
            model_config, "lora_target_modules", "q,k,v,o,ffn.0,ffn.2"
        )
        lora_rank = getattr(model_config, "lora_rank", 32)
        lora_checkpoint = getattr(model_config, "lora_checkpoint", None)
        enable_action = self.enable_action
        only_train_view_attention = self.only_train_view_attention

        ### Load ckpt(s) from model_paths into pipe. Training may pass
        ### init_action_from_dit_if_missing=True so that video-only warmstart
        ### re-inits action from the loaded DiT; serving uses the default
        ### (False) and supplies action ckpt separately.
        if model_paths is not None:
            self.pipe.load_partial_state_dict(
                model_paths,
                enable_action=enable_action,
                init_action_from_dit_if_missing=True,
                log_fn=safe_print,
            )

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint=lora_checkpoint,
            enable_fp8_training=False,
        )

        if only_train_view_attention:
            self.pipe.requires_grad_(False)
            self.pipe.eval()
            self.pipe.dit.train()
            for name, param in self.pipe.dit.named_parameters():
                if any(
                    keyword in name
                    for keyword in ["projector", "view_attn", "view_modulation"]
                ):
                    param.requires_grad = True

        self.apply_custom_training_rules()

    def apply_custom_training_rules(self):
        """
        Custom parameter training rules
        Can implement more fine-grained parameter control here, including learning rate settings for different parameters
        """
        safe_print("=== Applying custom parameter training rules ===")

        # Count parameters for each model component separately
        model_components = {
            "text_encoder": 0,
            "dit": 0,
            "vae": 0,
            "image_encoder": 0,
            "motion_controller": 0,
            "vace": 0,
            "action_transformer": 0,
            "action_conditioner": 0,
            "action_encoder": 0,
            "action_decoder": 0,
            "other": 0,
        }

        trainable_components = {
            "text_encoder": 0,
            "dit": 0,
            "vae": 0,
            "image_encoder": 0,
            "motion_controller": 0,
            "vace": 0,
            "action_transformer": 0,
            "action_conditioner": 0,
            "action_encoder": 0,
            "action_decoder": 0,
            "other": 0,
        }

        # Iterate through all parameters and classify statistics
        for name, param in self.pipe.named_parameters():
            param_count = param.numel()

            # Classify by parameter name - more precise matching
            if "text_encoder" in name:
                model_components["text_encoder"] += param_count
                if param.requires_grad:
                    trainable_components["text_encoder"] += param_count
            elif name.startswith("dit.") or name == "dit":
                model_components["dit"] += param_count
                if param.requires_grad:
                    trainable_components["dit"] += param_count
            elif "vae" in name:
                model_components["vae"] += param_count
                if param.requires_grad:
                    trainable_components["vae"] += param_count
            elif "image_encoder" in name:
                model_components["image_encoder"] += param_count
                if param.requires_grad:
                    trainable_components["image_encoder"] += param_count
            elif "motion_controller" in name:
                model_components["motion_controller"] += param_count
                if param.requires_grad:
                    trainable_components["motion_controller"] += param_count
            elif "vace" in name:
                model_components["vace"] += param_count
                if param.requires_grad:
                    trainable_components["vace"] += param_count
            elif "action_conditioner" in name:
                model_components["action_conditioner"] += param_count
                if param.requires_grad:
                    trainable_components["action_conditioner"] += param_count
            elif "action_encoder" in name:
                model_components["action_encoder"] += param_count
                if param.requires_grad:
                    trainable_components["action_encoder"] += param_count
            elif "action_decoder" in name:
                model_components["action_decoder"] += param_count
                if param.requires_grad:
                    trainable_components["action_decoder"] += param_count
            elif "action_transformer" in name:
                model_components["action_transformer"] += param_count
                if param.requires_grad:
                    trainable_components["action_transformer"] += param_count
            else:
                model_components["other"] += param_count
                if param.requires_grad:
                    trainable_components["other"] += param_count

        # Print parameter statistics for each component
        safe_print("\n" + "=" * 80)
        safe_print("                   Model Component Parameter Statistics")
        safe_print("=" * 80)
        total_params = sum(model_components.values())
        total_trainable = sum(trainable_components.values())

        safe_print(
            f"{'Component':<20s} {'Total Params':>12s} {'Ratio':>8s} {'Trainable':>12s} {'Train Ratio':>10s}"
        )
        safe_print("-" * 80)

        for component, count in model_components.items():
            if count > 0:
                trainable_count = trainable_components[component]
                trainable_ratio = trainable_count / count if count > 0 else 0
                total_ratio = count / total_params if total_params > 0 else 0
                safe_print(
                    f"{component:<20s} {count/1e9:>10.2f}B {total_ratio:>7.1%} {trainable_count/1e9:>10.2f}B {trainable_ratio:>10.1%}"
                )

        safe_print("-" * 80)
        safe_print(
            f"{'Total':<20s} {total_params/1e9:>10.2f}B {1.0:>7.1%} {total_trainable/1e9:>10.2f}B {total_trainable/total_params:>10.1%}"
        )
        safe_print("=" * 80)
        safe_print(
            f"Total parameters: {total_params/1e9:.2f}B ({total_params:,} params)"
        )
        safe_print(
            f"Trainable parameters: {total_trainable/1e9:.2f}B ({total_trainable:,} params)"
        )
        safe_print(f"Trainable ratio: {total_trainable/total_params:.2%}")
        safe_print("=" * 80)

        # Example: custom rules - can set different training states based on parameter names
        custom_rules = {
            # action_decoder   action_transformer   action_encoder
            # text_encoder   dit    vae    image_encoder
            # Example rule: if parameter name contains these keywords, set as trainable
            "custom_trainable_keywords": [
                # "attention",  # all attention layers
                # "norm",       # all normalization layers
                # "bias",       # all bias parameters
                "project_out",  # Qwen3.5 adapter projection layer (must be trainable)
            ],
            # Example rule: if parameter name contains these keywords, freeze
            "custom_freeze_keywords": [
                # "embeddings", # freeze all embedding layers
                # "encoder",    # freeze encoder
            ],
        }

        # Apply custom rules
        modified_params = 0
        for name, param in self.pipe.named_parameters():
            original_requires_grad = param.requires_grad

            # Check if should be set as trainable
            for keyword in custom_rules["custom_trainable_keywords"]:
                if keyword in name.lower():
                    param.requires_grad = True
                    break

            # Check if should be frozen
            for keyword in custom_rules["custom_freeze_keywords"]:
                if keyword in name.lower():
                    param.requires_grad = False
                    break

            # Record modification
            if original_requires_grad != param.requires_grad:
                modified_params += 1
                status = "trainable" if param.requires_grad else "frozen"
                safe_print(f"Modified parameter status: {name} -> {status}")

        safe_print(f"Modified training status for {modified_params} parameters")
        safe_print("=== Custom rules applied ===\n")

    def get_parameter_groups_with_lr(self, base_lr=5e-5):
        """
        Set different learning rates for different parameter groups
        Return a list of parameter groups suitable for optimizer
        """
        safe_print("=== Creating parameter groups with different learning rates ===")

        # Use preset learning rate group configuration
        lr_rules = {
            "action_components": {
                "lr": 2e-4,
                "keywords": ["action_encoder", "action_decoder", "action_transformer"],
            },
            "dit_model": {"lr": base_lr, "keywords": ["dit"]},
            "default": {"lr": base_lr, "keywords": []},  # Add default group
        }

        parameter_groups = {}
        for group_name, rule in lr_rules.items():
            parameter_groups[group_name] = {"params": [], "lr": rule["lr"]}

        # Assign parameters to different groups
        for name, param in self.pipe.named_parameters():
            if not param.requires_grad:
                continue

            assigned = False

            # Use keyword matching to assign parameter groups
            for group_name, rule in lr_rules.items():
                if group_name == "default":
                    continue

                for keyword in rule["keywords"]:
                    if keyword in name.lower():
                        parameter_groups[group_name]["params"].append(param)
                        # safe_print(f"Parameter {name} assigned to group {group_name} (lr={rule['lr']})")
                        assigned = True
                        break
                if assigned:
                    break

            # If no matching rule, assign to default group
            if not assigned:
                parameter_groups["default"]["params"].append(param)

        # Filter out empty parameter groups
        final_groups = []
        for group_name, group in parameter_groups.items():
            if group["params"]:
                final_groups.append(group)
                safe_print(
                    f"Parameter group {group_name}: {len(group['params'])} params, lr={group['lr']}"
                )

        safe_print("=== Parameter groups created ===\n")
        return final_groups

    def _select_history_frames(self, tensor):
        """Select image_history_length frames from tensor [B, T, ...].
        The most recent frame is always included. Remaining frames are sampled
        with gap obs_history_stride between them (0 = consecutive).
        If T is insufficient, earlier indices are clamped to 0.
        Works for any trailing dimensions (images [B,T,H,W,C] or lowdim [B,T,D]).
        """
        N = self.image_history_length
        if N == 1 or self.obs_history_stride == 0:
            return tensor[:, -N:]
        stride = self.obs_history_stride + 1  # gap n → step n+1
        T = tensor.shape[1]
        # i=0 → most recent frame (T-1), i=1 → T-1-stride, ...
        indices = sorted([max(0, T - 1 - i * stride) for i in range(N)])
        return tensor[:, indices]

    def _process_video_data(self, data, view_suffix=""):
        """
        Process video data (RGB or depth), logic is exactly the same.
        Uses unified slot keys (view1, ..., viewN) from vg_processor, not camera names.
        N is determined dynamically from the actual data (1–N cameras).
        Args:
            data: Data dictionary
            view_suffix: View suffix, e.g. '' for RGB, '_depth' for depth
        Returns:
            concatenated_video: Concatenated video data
        """
        num_views = (
            len(data.get("camera_names", [[]])[0])
            if "camera_names" in data
            else len(VIEW_SLOT_KEYS)
        )
        slot_keys = get_view_slot_keys(num_views)
        for view_key in slot_keys:
            key_with_suffix = view_key + view_suffix
            if (
                key_with_suffix not in data["obs"]
                or key_with_suffix not in data["next_obs"]
            ):
                raise ValueError(
                    f"Missing required key '{key_with_suffix}' in obs/next_obs. "
                    f"Expected view slot keys={slot_keys}, obs_keys={list(data['obs'].keys())}, "
                    f"next_obs_keys={list(data['next_obs'].keys())}"
                )

        if self.event_level:
            prob = random.random()
            if prob < self.view_keep_all_prob:
                used_slots = slot_keys
            else:
                valid_subsets = []
                for k in range(1, len(slot_keys)):
                    for subset in combinations(slot_keys, k):
                        valid_subsets.append(list(subset))
                if not valid_subsets:
                    raise ValueError(
                        "No valid view subsets generated in event-level mode"
                    )
                used_slots = random.choice(valid_subsets)
        else:
            used_slots = slot_keys

        frames_list = []
        for view_key in used_slots:
            key_with_suffix = view_key + view_suffix
            obs_frame = self._select_history_frames(
                data["obs"][key_with_suffix]
            )  # [batch, image_history_length, height, width, channels]
            next_obs_frames = data["next_obs"][key_with_suffix]
            concat_frames = torch.cat([obs_frame, next_obs_frames], dim=1)
            frames_list.append(concat_frames)
        data["used_view_keys"] = used_slots
        return frames_list

    def _gen_mask_for(
        self,
        view_mask,
        idx,
        kernel,
        h=11,
        w=14,
        patch_size=2,
        num_views=3,
        threshold=4,
        min_area=9,
    ):
        reference = []
        tokens_per_view = view_mask.shape[1] // num_views
        bsz = len(idx)
        for i, j in enumerate(idx):
            reference.append(
                torch.cat(
                    [
                        view_mask[
                            i,
                            tokens_per_view * j : tokens_per_view * (j + 1),
                            : tokens_per_view * j,
                        ],
                        view_mask[
                            i,
                            tokens_per_view * j : tokens_per_view * (j + 1),
                            tokens_per_view * (j + 1) :,
                        ],
                    ],
                    dim=-1,
                )
            )
        r = torch.stack(reference)
        r = torch.sum(r, dim=-1)
        r = (r >= threshold).to(torch.float16).view(-1, h, w)
        length = kernel.shape[-1]
        pad = length // 2
        m = (
            torch.nn.functional.conv2d(r[:, None, :, :], kernel, padding=pad)[
                :, 0, :, :
            ]
            >= min_area
        )
        mt = torch.zeros(
            (bsz, num_views, h, w), dtype=torch.float16, device=view_mask.device
        )

        def safe_choice(x):
            if len(x) == 0:
                return None
            return random.choice(x)

        indices = [safe_choice(torch.nonzero(x)) for x in m]

        def bound(x, lower, upper):
            if x < lower:
                return lower
            if x >= upper:
                return upper - 1
            return x

        for i, (j, index) in enumerate(zip(idx, indices)):
            if index is not None:
                lh, rh = bound(index[0] - pad, 0, h), bound(index[0] + pad + 1, 0, h)
                lw, rw = bound(index[1] - pad, 0, w), bound(index[1] + pad + 1, 0, w)
                mt[i, j, lh:rh, lw:rw] = r[i, lh:rh, lw:rw]

        mt = mt.view(-1, h, w)[:, None, None, :, :]
        mt = torch.nn.functional.interpolate(
            mt, scale_factor=(1, patch_size, patch_size), mode="nearest"
        )
        return mt

    def forward_preprocess(self, data, unit_process=True):
        # wallx preprocess
        read_whs = {}
        if "obs" in data:
            for key in data["obs"]:
                if key.startswith("view"):
                    read_whs[key] = data["obs"][key].shape[2:4][::-1]

        if "obs" in data and "next_obs" in data:
            frames_list = self._process_video_data(data, view_suffix="")
            data["video"] = frames_list

            if self.event_level:
                caption = data.get("caption", "")
                # caption may be a list of strings when batch_size > 1
                if isinstance(caption, list) and len(caption) == 1:
                    caption = caption[0]
                data["prompt"] = caption
            else:
                data["prompt"] = build_prompt_from_data(
                    data,
                    use_qwen25=getattr(self.pipe, "use_qwen25", False),
                    prompt_template=self.prompt_template,
                    qwen25_prompt_template=self.qwen25_prompt_template,
                    prompt_priority_order=getattr(self, "prompt_priority_order", None),
                )

        ####################################################
        # CFG-sensitive parameters
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}

        # CFG-unsensitive parameters
        video_0 = data["video"][0]
        assert isinstance(
            video_0, torch.Tensor
        ), f"data['video'][0] must be torch.Tensor, got {type(video_0)}"
        # video_0: [B, T, H, W, C]
        _, num_frames, height, width, _ = video_0.shape

        num_views = len(data["video"])
        used_view_keys = data.get("used_view_keys", None)
        if used_view_keys is None:
            raise ValueError("Missing 'used_view_keys' in batch data")
        if "camera_names" not in data:
            raise ValueError("Missing required 'camera_names' in batch data")
        camera_names_batch = data["camera_names"]
        if not isinstance(camera_names_batch, list) or len(camera_names_batch) == 0:
            raise ValueError(
                f"'camera_names' must be non-empty list, got {type(camera_names_batch)}"
            )
        # Support per-sample camera_names within a batch:
        # camera_names_batch is expected to be List[List[str]] with length B.
        if not isinstance(camera_names_batch[0], list):
            raise ValueError(
                f"Each item in 'camera_names' must be list[str], got {type(camera_names_batch[0])}"
            )
        slot_indices = []
        for slot in used_view_keys:
            if not slot.startswith("view"):
                raise ValueError(f"Invalid view slot '{slot}', expected 'viewN'")
            slot_idx = int(slot[4:]) - 1
            if slot_idx < 0:
                raise ValueError(f"view slot index out of range: {slot}")
            slot_indices.append(slot_idx)
        # Per-sample view_ids: [B, V_used]
        B = video_0.shape[0]
        if len(camera_names_batch) != B:
            raise ValueError(
                f"camera_names batch size mismatch: len(camera_names)={len(camera_names_batch)} != B={B}"
            )
        view_ids_batch = []
        for b in range(B):
            names = camera_names_batch[b]
            if not isinstance(names, list):
                raise ValueError(
                    f"Each item in 'camera_names' must be list[str], got {type(names)} at b={b}"
                )
            for slot_idx in slot_indices:
                if slot_idx >= len(names):
                    raise ValueError(
                        f"view slot index out of range for sample b={b}: "
                        f"slot_idx={slot_idx}, camera_names={names}"
                    )
            selected_camera_names = [names[i] for i in slot_indices]
            view_ids = []
            for cam_name in selected_camera_names:
                if cam_name not in self.physical_view_ids:
                    raise ValueError(
                        f"Missing camera name '{cam_name}' in physical_view_ids"
                    )
                view_ids.append(self.physical_view_ids[cam_name])
            view_ids_batch.append(view_ids)
        view_ids_batch = torch.as_tensor(view_ids_batch, dtype=torch.long)

        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "batch_size": video_0.shape[0],
            "num_views": num_views,  # subsequent view attention layer forward needs number of views for view-level rope
            "view_ids": view_ids_batch,  # [B, V] per-sample physical camera IDs for view-level RoPE
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }

        # Extra inputs
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = [
                    data["video"][i][:, : self.image_history_length]
                    for i in range(len(data["video"]))
                ]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            else:
                inputs_shared[extra_input] = data[extra_input]
        ### Carry action sequence (if exists)
        if isinstance(data, dict) and "action" in data:
            actions = data["action"]  # [B, T, D]
            agent_pos = data["obs"]["agent_pos"]  # [B, T_loaded, D]
            action_history = (
                data["action_history"] if "action_history" in data else None
            )
            # Apply same stride selection as obs images
            if (
                isinstance(agent_pos, torch.Tensor)
                and agent_pos.dim() == 3
                and agent_pos.shape[1] > 1
            ):
                agent_pos = self._select_history_frames(
                    agent_pos
                )  # [B, image_history_length, D]
            if (
                isinstance(action_history, torch.Tensor)
                and action_history.dim() == 3
                and action_history.shape[1] > 1
            ):
                action_history = self._select_history_frames(
                    action_history
                )  # [B, image_history_length, D]
            dof_mask = data["dof_mask"]
            if isinstance(actions, torch.Tensor):
                inputs_shared["actions"] = actions
            else:
                try:
                    inputs_shared["actions"] = torch.as_tensor(actions)
                except Exception:
                    pass
            if isinstance(agent_pos, torch.Tensor):
                inputs_shared["agent_pos"] = agent_pos
            else:
                try:
                    inputs_shared["agent_pos"] = torch.as_tensor(agent_pos)
                except Exception:
                    pass
            if isinstance(action_history, torch.Tensor):
                inputs_shared["action_history"] = action_history
            else:
                try:
                    inputs_shared["action_history"] = torch.as_tensor(action_history)
                except Exception:
                    pass
            if isinstance(dof_mask, torch.Tensor):
                inputs_shared["dof_mask"] = dof_mask
            else:
                try:
                    inputs_shared["dof_mask"] = torch.as_tensor(dof_mask)
                except Exception:
                    pass
        if "camera" in data:
            inputs_shared["camera"] = data["camera"]
            inputs_shared["camera_names"] = data["camera_names"]
            inputs_shared["used_view_keys"] = data["used_view_keys"]
            inputs_shared["unnormalized_agent_pos"] = data["unnormalized_agent_pos"]
            inputs_shared["read_whs"] = read_whs

        if get_sp_world_size() > 1 and (
            self.use_sightcone_matching or self.cross_view_masking_prob > 0
        ):
            raise NotImplementedError(
                "View/Patch masking only supports non-SP mode. "
                "Set sp_size=1 or disable use_sightcone_matching and cross_view_masking_prob."
            )

        view_masking = random.random() < self.cross_view_masking_prob
        if (
            self.use_sightcone_matching or view_masking
        ) and "camera" not in inputs_shared:
            raise ValueError(
                "View/Patch masking requires camera metadata in the batch. "
                "Check dataset camera_information_path and camera fields."
            )
        # Pipeline units will automatically process the input parameters.
        # during inference, pipe.__call__ will call forward_preprocess here twice, to avoid interference, the first time will block unit_runner here
        if unit_process:
            if view_masking and (not self.use_sightcone_matching):
                inputs_shared["silence_view_mask_result"] = True

            for unit in self.pipe.units:
                inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                    unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
                )

            if view_masking:
                if self.use_sightcone_matching:
                    view_mask = inputs_shared["view_mask"]
                else:
                    view_mask = inputs_shared["view_mask_silenced"]
                bsz = view_mask.shape[0]
                view_to_mask = [
                    random.choice(data["used_view_keys"]) for _ in range(bsz)
                ]
                view_idx = [int(i[4:]) - 1 for i in view_to_mask]
                length = (
                    random.randint(1, (self.cross_view_masking_max_len - 1) // 2) * 2
                    + 1
                )
                kernel = torch.ones(
                    (1, 1, length, length), dtype=torch.float16, device=view_mask.device
                )
                patch_size = self.pipe.dit.patch_size[-1]
                vae_size = self.pipe.vae.upsampling_factor
                scaling_size = patch_size * vae_size
                latent_mask = self._gen_mask_for(
                    view_mask,
                    view_idx,
                    kernel,
                    h=self.target_height // scaling_size,
                    w=self.target_width // scaling_size,
                    patch_size=patch_size,
                    num_views=len(data["used_view_keys"]),
                    threshold=4,
                    min_area=9,
                )
                inputs_shared["latent_mask"] = latent_mask
                inputs_shared["view_masking_condition"] = (
                    random.random() < self.cross_view_masking_condition_prob
                )

        return {**inputs_shared, **inputs_posi}

    def pipe_inference(self, **pipe_kwargs):
        return self.pipe(**pipe_kwargs)

    def forward(
        self, data=None, batch_idx=0, inputs=None, *, pipe_inference_kwargs=None
    ):
        """Run training loss or FSDP2-safe pipe inference.

        Training callers pass ``data`` or precomputed ``inputs``. Validation
        callers pass ``pipe_inference_kwargs`` so the call still enters the
        FSDP2 root module before reaching ``self.pipe``.
        """
        if pipe_inference_kwargs is not None:
            return self.pipe_inference(**pipe_inference_kwargs)

        if data is None and inputs is None:
            raise ValueError(
                "WanTrainingModule.forward requires data, inputs, or pipe_inference_kwargs"
            )

        if inputs is None:
            inputs = self.forward_preprocess(data)
        if self.enable_action and not getattr(self, "action_as_condition", False):
            models = {
                name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models
            }
        else:
            models = {
                name: getattr(self.pipe, name)
                for name in self.pipe.in_iteration_models
                if name != "action_transformer"
            }
        loss = self.pipe.training_loss(**models, **inputs, batch_idx=batch_idx)
        return loss


# Module-level exports
_INSTANCE_ATTRS = WanTrainingModule._INSTANCE_ATTRS
_PIPE_PARAMS = WanTrainingModule._PIPE_PARAMS
