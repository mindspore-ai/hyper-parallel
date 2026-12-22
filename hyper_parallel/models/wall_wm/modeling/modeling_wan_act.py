# Copyright 2026 X-Square-Robot
# Copyright 2026 Huawei Technologies Co., Ltd (modifications)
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
# Derived from X-Square-Robot/wall-wm: wall_wm/model/vga/modeling/modeling_wan_act.py
# Modified by Huawei Technologies Co., Ltd. for HyperParallel integration.
# See ../NOTICE.txt and ../THIRD_PARTY_NOTICES.txt for provenance and third-party terms.
import torch
import os
import json
import random
from itertools import combinations
from peft import LoraConfig, inject_adapter_in_model


from hyper_parallel.models.wall_wm.pipeline.config import ModelConfig
from hyper_parallel.models.wall_wm.modeling.wan_video import WanVideoPipeline
from hyper_parallel.models.wall_wm.utils.io import load_state_dict
from hyper_parallel.models.wall_wm.utils.data_utils import build_prompt_from_data
from hyper_parallel.models.wall_wm.utils.constant import PHYSICAL_VIEW_IDS
from hyper_parallel.models.wall_wm.utils.constant import VIEW_SLOT_KEYS, get_view_slot_keys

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
    """Native PEFT injection and pipeline construction shared by training modes."""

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

    # WanVideoPipeline parameters
    _PIPE_PARAMS = [
        ("enable_action", True),
        ("action_dim", 14),
        ("action_loss_weight", 1.0),
        ("video_loss_weight", 1.0),
        ("video_loss_weight_start_step", 15000),
        ("ignore_video_loss", False),
        ("constraint_loss_weight", 0.0),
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
        ("gradient_checkpointing_stride", 1, None),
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
        ("prompt_template", None, None),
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
            "torch_dtype": getattr(model_config, "initialization_dtype", torch.bfloat16),
            "device": getattr(model_config, "initialization_device", "cpu"),
            "model_configs": model_configs,
            "action_video_block_mapping": mapping,
            "skip_text_encoder": skip_text_encoder,
            "random_init": model_config.random_init,
            "random_init_config": getattr(model_config, "random_init_config", None),
        }
        if model_config.random_init:
            if model_config.model_paths or model_config.lora_checkpoint:
                raise ValueError("random_init cannot be combined with model/LoRA checkpoints")
            if not skip_text_encoder:
                if not model_config.tokenizer_path:
                    raise ValueError("random_init requires a local tokenizer_path")
                pipe_kwargs["tokenizer_config"] = ModelConfig(path=model_config.tokenizer_path)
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
                    prompt_template=self.prompt_template,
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
            "gradient_checkpointing_stride": self.gradient_checkpointing_stride,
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
