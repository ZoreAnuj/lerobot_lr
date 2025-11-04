#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
from __future__ import annotations

import math
import re
from collections import deque
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import (
    ACT,
    ACTDecoder,
    ACTEncoder,
    ACTPolicy,
    ACTSinusoidalPositionEmbedding2d,
    create_sinusoidal_pos_embedding,
)
from lerobot.policies.luckyact.configuration_luckyact import LuckyACTConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


def _ensure_float01(img: Tensor) -> Tensor:
    # Convert to float32 and scale to [0, 1] if needed
    x = img
    if x.dtype != torch.float32 and x.dtype != torch.float64:
        x = x.float()
    # Heuristic: if max > 1.5 assume 0-255 range
    with torch.no_grad():
        max_val = x.max()
    if max_val > 1.5:
        x = x / 255.0
    return x


class LuckyACTPolicy(ACTPolicy):
    config_class = LuckyACTConfig
    name = "luckyact"

    def __init__(self, config: LuckyACTConfig):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config

        self.model = LuckyACT(config)

        if config.temporal_ensemble_coeff is not None:
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)

        self.reset()

    def verify_clip_usage(self) -> dict[str, Any]:
        """Verify that CLIP is being used and ResNet is not."""
        if not hasattr(self.model, "clip_vision"):
            return {"using_clip": False, "error": "clip_vision not found"}
        
        has_resnet = hasattr(self.model, "backbone")
        clip_frozen = all(not p.requires_grad for p in self.model.clip_vision.parameters())
        
        return {
            "using_clip": True,
            "clip_model": self.config.clip_model_name,
            "clip_frozen": clip_frozen,
            "resnet_removed": not has_resnet,
            "use_clip_vision_flag": getattr(self.model, "use_clip_vision", False),
        }


class LuckyACT(ACT):
    """ACT network variant that uses a frozen CLIP ViT as the vision backbone."""

    def __init__(self, config: LuckyACTConfig):
        super().__init__(config)
        self.config = config

        # Replace ResNet backbone with CLIP ViT
        self.use_clip_vision = False
        if self.config.image_features:
            try:
                from transformers import CLIPVisionModel
            except Exception as e:  # pragma: no cover
                raise ImportError(
                    "LuckyACT requires 'transformers'. Please install with `pip install transformers`."
                ) from e

            # Remove unused ResNet backbone to save memory
            if hasattr(self, "backbone"):
                del self.backbone

            self.clip_vision = CLIPVisionModel.from_pretrained(self.config.clip_model_name)
            if self.config.freeze_backbone:
                for p in self.clip_vision.parameters():
                    p.requires_grad = False

            hidden_size = self.clip_vision.config.hidden_size
            self.clip_grid_size = self.clip_vision.config.image_size // self.clip_vision.config.patch_size

            # Project CLIP patch token channels to transformer width
            # (This overrides the one created by ACT.__init__ which used ResNet features)
            self.encoder_img_feat_input_proj = nn.Conv2d(hidden_size, config.dim_model, kernel_size=1)
            self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
            self.use_clip_vision = True

            # Optional per-camera adapters (bottleneck residuals) over CLIP token embeddings
            self.image_feature_keys: list[str] = list(self.config.image_features.keys())
            if getattr(self.config, "per_camera_adapters", False) and len(self.image_feature_keys) > 0:
                if self.config.adapter_type != "bottleneck":
                    raise NotImplementedError("Only 'bottleneck' adapter_type is supported in LuckyACT")

                class BottleneckAdapter(nn.Module):
                    def __init__(self, hidden_dim: int, reduction: int):
                        super().__init__()
                        bottleneck = max(1, hidden_dim // max(1, reduction))
                        self.down = nn.Linear(hidden_dim, bottleneck)
                        self.act = nn.ReLU()
                        self.up = nn.Linear(bottleneck, hidden_dim)

                    def forward(self, x: Tensor) -> Tensor:  # x: (B, N, H)
                        return self.up(self.act(self.down(x)))

                # Sanitize module names (no dots or special characters)
                def _safe_name(name: str) -> str:
                    return re.sub(r"[^0-9a-zA-Z_]", "_", name)

                self.cam_adapter_name_by_key = {key: _safe_name(key) for key in self.image_feature_keys}
                self.cam_adapters = nn.ModuleDict(
                    {
                        self.cam_adapter_name_by_key[key]: BottleneckAdapter(
                            hidden_size, self.config.adapter_reduction
                        )
                        for key in self.image_feature_keys
                    }
                )
            else:
                self.cam_adapters = None

        # Encoder/decoder constructed by ACT.__init__; we only swapped visual path.

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        # Copied from ACT.forward with the image branch adapted to CLIP outputs
        if self.config.use_vae and self.training:
            assert ACTION in batch, (
                "actions must be provided when using the variational objective in training mode."
            )

        batch_size = (
            batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        )

        # Prepare the latent for input to the transformer encoder.
        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = self.vae_encoder_cls_embed.weight.repeat(batch_size, 1, 1)  # (B, 1, D)
            if self.config.robot_state_feature:
                robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                robot_state_embed = robot_state_embed.unsqueeze(1)  # (B, 1, D)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])  # (B, S, D)

            if self.config.robot_state_feature:
                vae_encoder_input = [cls_embed, robot_state_embed, action_embed]
            else:
                vae_encoder_input = [cls_embed, action_embed]
            vae_encoder_input = torch.cat(vae_encoder_input, axis=1)

            pos_embed = self.vae_encoder_pos_enc.clone().detach()  # (1, S+2, D)

            cls_joint_is_pad = torch.full(
                (batch_size, 2 if self.config.robot_state_feature else 1), False, device=batch[OBS_STATE].device
            )
            key_padding_mask = torch.cat([cls_joint_is_pad, batch["action_is_pad"]], axis=1)

            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2), pos_embed=pos_embed.permute(1, 0, 2), key_padding_mask=key_padding_mask
            )[0]
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
                batch[OBS_STATE].device
            )

        # Prepare transformer encoder inputs.
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))

        if self.config.image_features:
            assert self.use_clip_vision, "LuckyACT expected CLIP vision backbone to be initialized."

            # CLIP preprocessing (resize + normalize to CLIP stats)
            # We avoid adding torchvision transforms dependency by using torch ops.
            clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=latent_sample.device).view(1, 3, 1, 1)
            clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=latent_sample.device).view(1, 3, 1, 1)

            for cam_idx, img in enumerate(batch[OBS_IMAGES]):
                x = _ensure_float01(img.to(latent_sample.device))
                x = F.interpolate(x, size=(self.config.clip_image_size, self.config.clip_image_size), mode="bilinear", align_corners=False)
                x = (x - clip_mean) / clip_std

                # CLIP forward
                outs = self.clip_vision(pixel_values=x)
                token_seq = outs.last_hidden_state  # (B, 1+N, hidden)
                patch_tokens = token_seq[:, 1:, :]  # (B, N, H), drop CLS

                # Per-camera adapter (if enabled)
                if self.cam_adapters is not None:
                    raw_key = self.image_feature_keys[cam_idx] if cam_idx < len(self.image_feature_keys) else f"cam_{cam_idx}"
                    safe_key = (
                        self.cam_adapter_name_by_key.get(raw_key)
                        if hasattr(self, "cam_adapter_name_by_key")
                        else re.sub(r"[^0-9a-zA-Z_]", "_", raw_key)
                    )
                    if safe_key in self.cam_adapters:
                        patch_tokens = patch_tokens + self.cam_adapters[safe_key](patch_tokens)

                # Reshape to 2D grid for conv + 2D pos-emb
                g = self.clip_grid_size
                patch_tokens = patch_tokens.transpose(1, 2).reshape(x.shape[0], -1, g, g)  # (B, hidden, g, g)

                cam_pos_embed = self.encoder_cam_feat_pos_embed(patch_tokens).to(dtype=patch_tokens.dtype)
                cam_features = self.encoder_img_feat_input_proj(patch_tokens)

                # (sequence, batch, dim)
                cam_features = cam_features.flatten(2).permute(2, 0, 1)
                cam_pos_embed = cam_pos_embed.flatten(2).permute(2, 0, 1)

                encoder_in_tokens.extend(list(cam_features))
                encoder_in_pos_embed.extend(list(cam_pos_embed))

        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)

        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        decoder_out = self.decoder(
            decoder_in,
            encoder_out,
            encoder_pos_embed=encoder_in_pos_embed,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )

        decoder_out = decoder_out.transpose(0, 1)
        actions = self.action_head(decoder_out)
        return actions, (mu, log_sigma_x2)


