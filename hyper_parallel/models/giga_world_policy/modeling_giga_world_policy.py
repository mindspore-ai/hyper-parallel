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
"""GigaWorld-Policy model under HyperParallel with the native MoT forward/loss."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import torch
from torch import nn
from transformers.utils import ModelOutput

from hyper_parallel.models.giga_world_policy.adapter.initialization import (
    initialize_random_parameters,
    load_wan_weights,
)
from hyper_parallel.models.giga_world_policy.configuration_giga_world_policy import GigaWorldPolicyConfig

logger = logging.getLogger(__name__)
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


@dataclass
class GigaWorldPolicyOutput(ModelOutput):
    """Keep the differentiable objective separate from log-only sub-losses."""

    loss: torch.Tensor | None = None
    visual_loss: torch.Tensor | None = None
    action_loss: torch.Tensor | None = None
    extra_metrics: dict[str, torch.Tensor] | None = None


class GigaWorldPolicyForActionTraining(nn.Module):
    """Wrap the native CasualWorldActionTransformer_MoT with the native trainer loss."""

    def __init__(self, config: GigaWorldPolicyConfig) -> None:
        super().__init__()
        if not isinstance(config, GigaWorldPolicyConfig):
            raise TypeError("GigaWorldPolicyForActionTraining requires GigaWorldPolicyConfig")
        self.config = config
        from world_action_model.models import CasualWorldActionTransformer_MoT  # pylint: disable=import-outside-toplevel

        self.transformer = CasualWorldActionTransformer_MoT(**config.transformer)
        if config.enable_gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
        self.visual_flow_shift = config.visual_flow_shift
        self.action_flow_shift = config.action_flow_shift
        self.expand_timesteps = config.expand_timesteps
        self.action_repeats = config.action_repeats
        self.state_repeats = config.state_repeats
        self._compute_dtype = _DTYPES[config.compute_dtype]
        self._vae_dtype = _DTYPES[config.vae_dtype]
        self._weight_stats: dict[str, Any] = {}
        self._hp_weights_initialized = False
        # Frozen VAE stays outside the FSDP/DDP module tree, matching the native trainer.
        object.__setattr__(self, "_vae", None)
        object.__setattr__(self, "_latents_mean", None)
        object.__setattr__(self, "_latents_std", None)

    # ------------------------------------------------------------------ VAE
    def _ensure_vae(self, device: torch.device | None = None) -> Any:
        vae = self._vae
        if vae is None:
            from diffusers.models import AutoencoderKLWan  # pylint: disable=import-outside-toplevel
            if not self.config.vae_pretrained:
                raise ValueError("GWP vae_pretrained path is required")
            if device is None:
                device = next(self.transformer.parameters()).device
            vae = AutoencoderKLWan.from_pretrained(self.config.vae_pretrained)
            vae.requires_grad_(False)
            vae.eval()
            vae.to(device=device, dtype=self._vae_dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(
                device=device, dtype=self._vae_dtype
            )
            std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
                device=device, dtype=self._vae_dtype
            )
            object.__setattr__(self, "_vae", vae)
            object.__setattr__(self, "_latents_mean", mean)
            object.__setattr__(self, "_latents_std", std)
        elif device is not None:
            current = next(vae.parameters()).device
            if current != device:
                vae.to(device=device)
                object.__setattr__(self, "_latents_mean", self._latents_mean.to(device=device))
                object.__setattr__(self, "_latents_std", self._latents_std.to(device=device))
        return self._vae

    def forward_vae(self, images: torch.Tensor) -> torch.Tensor:
        """Encode pixel videos with the native fp32 Wan VAE and normalize latents."""
        vae = self._ensure_vae(images.device)
        images = images.to(dtype=vae.dtype)
        with torch.no_grad():
            # b t c h w -> b c t h w
            input_video = images.permute(0, 2, 1, 3, 4).contiguous()
            latents = vae.encode(input_video).latent_dist.mode()
        latents = (latents - self._latents_mean) * self._latents_std
        return latents

    # ---------------------------------------------------------- weights init
    def initialize_weights(self) -> None:
        """Initialize materialized shards and load Wan2.2 weights like native."""
        if self._hp_weights_initialized:
            return
        if any(parameter.is_meta for parameter in self.parameters()):
            raise ValueError("Materialize GigaWorld-Policy parameters before initialize_weights()")
        initialize_random_parameters(self.transformer)
        if self.config.transformer_pretrained:
            self._weight_stats = load_wan_weights(
                self.transformer,
                self.config.transformer_pretrained,
                strict_load=self.config.strict_load,
                skip_action_expert=self.config.skip_action_expert,
            )
            logger.info("Loaded GigaWorld-Policy Wan weights: %s", self._weight_stats)
        device = next(self.transformer.parameters()).device
        self._ensure_vae(device=device)
        self._hp_weights_initialized = True

    # -------------------------------------------------------------- forward
    @staticmethod
    def _get_timestep_and_sigma(batch_size: int, ndim: int, flow_shift: float, device: torch.device):
        sigma = torch.rand(batch_size).to(device)
        sigma = flow_shift * sigma / (1 + (flow_shift - 1) * sigma)
        timestep = torch.round(sigma * 1000).long()
        sigma = timestep.float() / 1000
        while len(sigma.shape) < ndim:
            sigma = sigma.unsqueeze(-1)
        return timestep, sigma

    def _forward_native(self, batch_dict: dict[str, torch.Tensor]) -> GigaWorldPolicyOutput:
        images = batch_dict["images"]
        bs = images.shape[0]
        device = images.device
        prompt_embeds = batch_dict["prompt_embeds"]
        action = batch_dict["action"]
        state = batch_dict["state"]
        embodiment_id = batch_dict["embodiment_id"]

        visual_timestep, visual_sigma = self._get_timestep_and_sigma(
            bs, images.ndim, self.visual_flow_shift, device
        )
        action_timestep, action_sigma = self._get_timestep_and_sigma(
            bs, action.ndim, self.action_flow_shift, device
        )
        if self.state_repeats > 1:
            state = state.repeat(1, self.state_repeats, 1)
        if self.action_repeats > 1:
            action = action.repeat(1, self.action_repeats, 1)

        visual_latents = self.forward_vae(images)
        visual_noise = torch.randn_like(visual_latents)
        visual_target = visual_noise - visual_latents
        noisy_latents = visual_noise * visual_sigma + visual_latents * (1 - visual_sigma)

        action_noise = torch.randn_like(action)
        action_target = action_noise - action
        noisy_action = action_noise * action_sigma + action * (1 - action_sigma)

        prompt_embeds = prompt_embeds.to(self._compute_dtype)
        if "ref_images" not in batch_dict:
            raise ValueError("GigaWorld-Policy requires ref_images in the batch")

        if not self.expand_timesteps:
            ref_images = batch_dict["ref_images"]
            ref_latents = self.forward_vae(ref_images)
            num_frames = images.shape[1]
            batch_size = ref_latents.shape[0]
            latent_height = ref_latents.shape[-2]
            latent_width = ref_latents.shape[-1]
            mask_lat_size = torch.ones(batch_size, 1, num_frames, latent_height, latent_width)
            mask_lat_size[:, :, list(range(1, num_frames))] = 0
            first_frame_mask = mask_lat_size[:, :, 0:1]
            first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=4)
            mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
            mask_lat_size = mask_lat_size.view(batch_size, -1, 4, latent_height, latent_width)
            mask_lat_size = mask_lat_size.transpose(1, 2).to(ref_latents.device)
            condition = torch.concat([mask_lat_size, ref_latents], dim=1)
            insert_noisy_latents = torch.concat([noisy_latents, condition], dim=1)
        else:
            num_latent_frames = visual_latents.shape[2]
            latent_height = visual_latents.shape[-2]
            latent_width = visual_latents.shape[-1]
            ref_images = batch_dict["ref_images"][:, :1]
            ref_latents = self.forward_vae(ref_images)
            first_frame_mask = torch.ones(
                bs,
                1,
                num_latent_frames,
                latent_height,
                latent_width,
                dtype=visual_latents.dtype,
                device=visual_latents.device,
            )
            first_frame_mask[:, :, 0] = 0
            insert_noisy_latents = (1 - first_frame_mask) * ref_latents + first_frame_mask * noisy_latents

        insert_noisy_latents = insert_noisy_latents.to(self._compute_dtype)
        num_state_tokens = state.shape[1]
        num_action_tokens = action.shape[1]
        noisy_action = noisy_action.to(self._compute_dtype)
        state = state.to(self._compute_dtype)
        ref_latents = insert_noisy_latents[:, :, :1]
        noisy_latents = insert_noisy_latents[:, :, 1:]
        frame_per_tokens = first_frame_mask.shape[-1] * first_frame_mask.shape[-2] // 4
        num_latent_tokens = frame_per_tokens * first_frame_mask.shape[2]
        num_clean_latent_tokens = frame_per_tokens
        timestep = torch.zeros(
            bs,
            num_state_tokens + num_action_tokens + num_latent_tokens,
            device=noisy_latents.device,
            dtype=noisy_latents.dtype,
        )
        timestep[:, num_state_tokens + num_clean_latent_tokens:
                 num_state_tokens + num_clean_latent_tokens + num_action_tokens] = action_timestep[:, None]
        timestep[:, num_state_tokens + num_action_tokens + num_clean_latent_tokens:] = visual_timestep[:, None]

        visual_pred, action_pred = self.transformer(
            ref_latents=ref_latents,
            noisy_latents=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
            action=noisy_action,
            state=state,
            embodiment_id=embodiment_id,
        )
        visual_loss = ((visual_pred.float() - visual_target.float()) * first_frame_mask).pow(2).mean()
        action_loss = (action_pred.float() - action_target.float()).pow(2).mean()
        total_loss = visual_loss + action_loss
        return GigaWorldPolicyOutput(
            loss=total_loss,
            visual_loss=visual_loss,
            action_loss=action_loss,
            extra_metrics={"visual_loss": visual_loss.detach(), "action_loss": action_loss.detach()},
        )

    def forward(self, data: dict[str, Any] | None = None, global_step: int = 0,
                inputs: dict[str, Any] | None = None) -> GigaWorldPolicyOutput:
        """Run the native GWP flow-matching forward and losses."""
        del global_step
        batch = inputs if inputs is not None else data
        if batch is None:
            raise ValueError("GigaWorld-Policy forward requires a collated batch under 'data'")
        if isinstance(batch, (list, tuple)):
            if len(batch) != 1:
                raise ValueError("GigaWorld-Policy expects a single unwrapped micro batch")
            batch = batch[0]
        return self._forward_native(batch)
