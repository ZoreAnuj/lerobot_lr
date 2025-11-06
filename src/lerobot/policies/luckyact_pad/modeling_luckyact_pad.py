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

from typing import Any, Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F  # noqa: N812
from collections import deque
from torchvision.transforms.functional import rotate as tv_rotate
from torchvision.transforms.functional import InterpolationMode
import logging

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.luckyact.modeling_luckyact import LuckyACT, LuckyACTPolicy, _ensure_float01
from lerobot.policies.luckyact_pad.configuration_luckyact_pad import LuckyACTPADConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


class IDMHead(nn.Module):
    """Inverse Dynamics Model head.

    Predicts action_t from [z_t, z_t+1, Δproprio].
    """

    def __init__(self, z_dim: int, proprio_dim: int, action_dim: int):
        super().__init__()
        in_dim = z_dim * 2 + proprio_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, action_dim),
        )

    def forward(self, z_t: Tensor, z_tp1: Tensor, delta_proprio: Tensor) -> Tensor:
        x = torch.cat([z_t, z_tp1, delta_proprio], dim=-1)
        return self.net(x)


class RotHead(nn.Module):
    """Rotation prediction head (RotNet)."""

    def __init__(self, z_dim: int, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.GELU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class PADAdapter:
    """Minimal PAD adapter manager.

    Holds references to adapted modules (per-camera adapters, IDM head, Rot head)
    and builds optimizers for them. Step functions will be implemented later.
    """

    def __init__(self, model: "LuckyACTPAD", config: LuckyACTPADConfig):
        self.model = model
        self.config = config

        # Collect adapted parameter groups
        self.adapter_params: list[nn.Parameter] = []
        if getattr(self.model, "cam_adapters", None) is not None:
            self.adapter_params += list(self.model.cam_adapters.parameters())

        self.head_params: list[nn.Parameter] = []
        if getattr(self.model, "idm_head", None) is not None:
            self.head_params += list(self.model.idm_head.parameters())
        if getattr(self.model, "rot_head", None) is not None:
            self.head_params += list(self.model.rot_head.parameters())

        # Snapshot base (for L2-to-base) and EMA buffers
        self._base_params: list[Tensor] = [p.detach().clone() for p in self.adapted_parameters()]
        self._ema_params: list[Tensor] | None = None

        self.optim: torch.optim.Optimizer | None = None

    def build_optimizer(self) -> torch.optim.Optimizer:
        param_groups: list[dict[str, Any]] = []
        if self.adapter_params:
            param_groups.append({"params": self.adapter_params, "lr": self.config.pad_lr_adapters})
        if self.head_params:
            param_groups.append({"params": self.head_params, "lr": self.config.pad_lr_heads})
        if not param_groups:
            # No adaptable params; create a dummy optimizer on an empty list
            self.optim = torch.optim.AdamW([], lr=self.config.pad_lr_heads, weight_decay=self.config.pad_weight_decay)
        else:
            self.optim = torch.optim.AdamW(param_groups, weight_decay=self.config.pad_weight_decay)
        return self.optim

    def adapted_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.adapter_params
        yield from self.head_params

    @torch.no_grad()
    def update_ema(self) -> None:
        if not self.config.pad_use_ema:
            return
        params = list(self.adapted_parameters())
        if self._ema_params is None:
            self._ema_params = [p.detach().clone() for p in params]
            return
        decay = self.config.pad_ema_decay
        for i, p in enumerate(params):
            self._ema_params[i].mul_(decay).add_(p.detach(), alpha=1.0 - decay)

    def l2_to_base(self) -> Tensor:
        if self.config.pad_lambda_reg_to_base <= 0:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        total = 0.0
        for p, p0 in zip(self.adapted_parameters(), self._base_params):
            total = total + (p - p0).pow(2).sum()
        return total * self.config.pad_lambda_reg_to_base

    def drift_raw(self) -> Tensor:
        """Unscaled L2 drift (sum of squared diffs) from base over adapted params."""
        total = 0.0
        for p, p0 in zip(self.adapted_parameters(), self._base_params):
            total = total + (p - p0).pow(2).sum()
        return total

    @torch.no_grad()
    def apply_ema_to_model(self) -> None:
        """Copy EMA weights into the adapted modules (in-place)."""
        if self._ema_params is None:
            return
        for p, ema in zip(self.adapted_parameters(), self._ema_params):
            p.copy_(ema)

    @torch.no_grad()
    def reset_base_to_current(self) -> None:
        """Set the base snapshot to the current adapted parameters (use after loading weights)."""
        self._base_params = [p.detach().clone() for p in self.adapted_parameters()]


class LuckyACTPAD(LuckyACT):
    """LuckyACT variant with PAD heads attached.

    Reuses LuckyACT's vision and ACT transformer. Adds IDM and Rot heads.
    """

    def __init__(self, config: LuckyACTPADConfig):
        super().__init__(config)
        self.config = config

        z_dim = config.dim_model
        proprio_dim = self.config.robot_state_feature.shape[0] if self.config.robot_state_feature else 0
        action_dim = self.config.action_feature.shape[0]

        self.idm_head = IDMHead(z_dim=z_dim, proprio_dim=proprio_dim, action_dim=action_dim) if config.use_idm_head else None
        self.rot_head = RotHead(z_dim=z_dim) if config.use_rot_head else None

    @torch.no_grad()
    def encode_fused(self, encoder_out: Tensor) -> Tensor:
        """Extract fused latent token as z_fused from encoder output.

        Args:
            encoder_out: (S, B, D) encoder features.
        Returns:
            (B, D) fused representation.
        """
        # The first token corresponds to the latent token in ACT
        return encoder_out[0]

    def _encode_observation_to_encoder_out(self, obs: dict[str, Tensor]) -> Tensor:
        """Build encoder input tokens and run ACT encoder to get encoder_out for a single-step obs.

        Expects obs to contain per-camera keys present in config.image_features and OBS_STATE/OBS_ENV_STATE.
        """
        device = next(self.parameters()).device

        batch_size = obs[OBS_STATE].shape[0] if OBS_STATE in obs else (
            obs[OBS_ENV_STATE].shape[0] if OBS_ENV_STATE in obs else obs[list(obs.keys())[0]].shape[0]
        )

        # Latent (zeros when VAE not used)
        latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32, device=device)

        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if self.config.robot_state_feature and OBS_STATE in obs:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(obs[OBS_STATE].to(device)))
        if self.config.env_state_feature and OBS_ENV_STATE in obs:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(obs[OBS_ENV_STATE].to(device)))

        if self.config.image_features:
            assert self.use_clip_vision, "LuckyACTPAD expected CLIP vision backbone."
            clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
            clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

            for cam_idx, cam_key in enumerate(self.image_feature_keys):
                if f"{OBS_IMAGES}.{cam_key}" in obs:
                    x = obs[f"{OBS_IMAGES}.{cam_key}"].to(device)
                else:
                    # fallback: sometimes obs already gives list under OBS_IMAGES
                    x = obs[OBS_IMAGES][cam_idx].to(device)
                x = _ensure_float01(x)
                x = F.interpolate(x, size=(self.config.clip_image_size, self.config.clip_image_size), mode="bilinear", align_corners=False)
                x = (x - clip_mean) / clip_std

                with torch.no_grad():
                    outs = self.clip_vision(pixel_values=x)
                    token_seq = outs.last_hidden_state  # (B, 1+N, hidden)
                    patch_tokens = token_seq[:, 1:, :]  # (B, N, H)

                if self.cam_adapters is not None:
                    raw_key = cam_key
                    safe_key = self.cam_adapter_name_by_key.get(raw_key, raw_key)
                    if safe_key in self.cam_adapters:
                        patch_tokens = patch_tokens + self.cam_adapters[safe_key](patch_tokens)

                g = self.clip_grid_size
                patch_tokens = patch_tokens.transpose(1, 2).reshape(x.shape[0], -1, g, g)
                cam_pos_embed = self.encoder_cam_feat_pos_embed(patch_tokens).to(dtype=patch_tokens.dtype)
                cam_features = self.encoder_img_feat_input_proj(patch_tokens)

                cam_features = cam_features.flatten(2).permute(2, 0, 1)
                cam_pos_embed = cam_pos_embed.flatten(2).permute(2, 0, 1)

                encoder_in_tokens.extend(list(cam_features))
                encoder_in_pos_embed.extend(list(cam_pos_embed))

        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)
        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        return encoder_out


class LuckyACTPADPolicy(ACTPolicy):
    config_class = LuckyACTPADConfig
    name = "luckyact_pad"

    def __init__(self, config: LuckyACTPADConfig):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config

        self.model = LuckyACTPAD(config)
        self.pad = PADAdapter(self.model, config) if config.enable_pad else None

        # PAD runtime state
        self._buffer: deque[dict[str, Any]] = deque([], maxlen=config.pad_buffer_size) if config.enable_pad else None
        self._last_obs: dict[str, Tensor] | None = None
        self._last_action: Tensor | None = None
        self._step_count: int = 0
        self._logger = logging.getLogger(__name__)
        self._last_rot_acc: float | None = None

        if config.temporal_ensemble_coeff is not None:
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)

        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | torch.PathLike,
        *,
        config: LuckyACTPADConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,
        **kwargs,
    ) -> "LuckyACTPADPolicy":
        """Load pretrained weights and then reset PAD base snapshot to the loaded weights."""
        # Delegate to base loader to construct and load the instance
        policy: LuckyACTPADPolicy = PreTrainedPolicy.from_pretrained(  # type: ignore[assignment]
            pretrained_name_or_path=pretrained_name_or_path,
            config=config,  # type: ignore[arg-type]
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )
        if getattr(policy, "pad", None) is not None:
            policy.pad.reset_base_to_current()
        return policy

    def reset(self):
        super().reset()
        if self.pad is not None:
            self._last_obs = None
            self._last_action = None
            self._step_count = 0

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        # Call parent to get action
        action = super().select_action(batch)

        if self.pad is not None:
            # Enqueue transition using previous obs/action and current obs
            if self._last_obs is not None and self._last_action is not None:
                self._push_transition(self._last_obs, self._last_action, batch)
            # Update last obs/action
            self._last_obs = {k: v.detach().clone() for k, v in batch.items()}
            self._last_action = action.detach().clone()

            # Trigger PAD schedule
            self._step_count += 1
            if self.config.pad_trigger_every_steps and self._step_count % self.config.pad_trigger_every_steps == 0:
                self._run_pad_cycles()

        return action

    # -----------------------------
    # Buffer and PAD steps
    # -----------------------------
    def _push_transition(self, obs_t: dict[str, Tensor], action_t: Tensor, obs_tp1: dict[str, Tensor]) -> None:
        # Do not cross episode boundaries: reset() clears _last_obs so this only happens within episodes
        self._buffer.append({
            "obs": obs_t,
            "action": action_t,
            "next_obs": obs_tp1,
        })

    def _sample_transitions(self, batch_size: int) -> list[dict[str, Any]]:
        # Uniform sample
        idxs = torch.randint(low=0, high=len(self._buffer), size=(batch_size,)).tolist()
        return [self._buffer[i] for i in idxs]

    def _collate_frames(self, frames: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        # Stack along batch dim for keys present
        out: dict[str, Tensor] = {}
        keys = set().union(*[f.keys() for f in frames])
        for k in keys:
            vals = [f[k] for f in frames if k in f]
            if isinstance(vals[0], list):
                # For OBS_IMAGES list form, keep list of tensors
                out[k] = [torch.cat([v_i for v_i in zip(*vals)])]
            else:
                out[k] = torch.cat(vals, dim=0)
        return out

    def _run_pad_cycles(self) -> None:
        if self.pad is None or len(self._buffer) == 0:
            return
        optim = self.pad.build_optimizer()
        scaler = torch.cuda.amp.GradScaler(enabled=self.config.pad_use_amp)
        device = next(self.parameters()).device

        self.model.eval()  # keep encoder/decoder/clip in eval mode; gradients still flow to adapters/heads

        for _ in range(self.config.pad_num_cycles):
            # IDM phase
            idm_losses = []
            for _ in range(self.config.pad_k_idm_steps):
                if len(self._buffer) == 0 or not self.config.use_idm_head:
                    break
                batch = self._sample_transitions(self.config.pad_batch_size)
                idm_loss = self._idm_step(batch, scaler, optim, device)
                idm_losses.append(idm_loss)

            # ROT phase
            rot_losses = []
            rot_accs = []
            for _ in range(self.config.pad_k_rot_steps):
                if len(self._buffer) == 0 or not self.config.use_rot_head:
                    break
                frames = [item["obs"] for item in self._sample_transitions(self.config.pad_batch_size)]
                rot_loss, rot_acc = self._rot_step(frames, scaler, optim, device)
                rot_losses.append(rot_loss)
                rot_accs.append(rot_acc)

            # EMA update
            self.pad.update_ema()

            # Metrics and safety checks
            drift = float(self.pad.drift_raw().detach().cpu().item())
            idm_mean = float(torch.tensor(idm_losses).mean().item()) if idm_losses else float('nan')
            rot_mean = float(torch.tensor(rot_losses).mean().item()) if rot_losses else float('nan')
            rot_acc_mean = float(torch.tensor(rot_accs).mean().item()) if rot_accs else float('nan')
            self._last_rot_acc = rot_acc_mean if rot_accs else self._last_rot_acc

            self._logger.info(
                "PAD cycle: drift=%.4e, idm_loss=%.4f, rot_loss=%.4f, rot_acc=%.3f",
                drift, idm_mean, rot_mean, rot_acc_mean,
            )

            if self.config.pad_ema_autoswap:
                # Drift-based swap
                if self.config.pad_drift_autoswap_threshold is not None and drift > self.config.pad_drift_autoswap_threshold:
                    self._logger.warning("PAD: drift %.4e exceeds threshold %.4e, applying EMA weights.", drift, self.config.pad_drift_autoswap_threshold)
                    self.pad.apply_ema_to_model()
                # Accuracy-based swap
                if (
                    self.config.pad_rot_min_accuracy is not None
                    and self._last_rot_acc is not None
                    and self._last_rot_acc < self.config.pad_rot_min_accuracy
                ):
                    self._logger.warning("PAD: rot acc %.3f below threshold %.3f, applying EMA weights.", self._last_rot_acc, self.config.pad_rot_min_accuracy)
                    self.pad.apply_ema_to_model()

    def _idm_step(self, batch: list[dict[str, Any]], scaler, optim, device) -> float:
        # Build mini-batch tensors
        # Extract obs_t, obs_tp1, action_t
        obs_ts = [b["obs"] for b in batch]
        obs_tp1s = [b["next_obs"] for b in batch]
        actions = torch.cat([b["action"] for b in batch], dim=0).to(device)

        # For each obs dict, compute z_fused
        z_t_list, z_tp1_list, delta_p_list = [], [], []
        for obs_t, obs_tp1 in zip(obs_ts, obs_tp1s):
            enc_t = self.model._encode_observation_to_encoder_out(obs_t)
            enc_tp1 = self.model._encode_observation_to_encoder_out(obs_tp1)
            z_t = self.model.encode_fused(enc_t)
            z_tp1 = self.model.encode_fused(enc_tp1)
            z_t_list.append(z_t)
            z_tp1_list.append(z_tp1)
            if OBS_STATE in obs_t and OBS_STATE in obs_tp1:
                delta_p_list.append((obs_tp1[OBS_STATE] - obs_t[OBS_STATE]).to(device))
            else:
                delta_p_list.append(torch.zeros_like(actions[:, :1]).to(device).repeat(1, 0))  # no proprio

        z_t = torch.cat(z_t_list, dim=0)
        z_tp1 = torch.cat(z_tp1_list, dim=0)
        delta_p = torch.cat(delta_p_list, dim=0) if len(delta_p_list) > 0 else torch.zeros(z_t.shape[0], 0, device=device)

        # Forward IDM
        optim.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=self.config.pad_use_amp):
            a_pred = self.model.idm_head(z_t, z_tp1, delta_p)
            loss_idm = F.smooth_l1_loss(a_pred, actions)
            loss = loss_idm + self.pad.l2_to_base()

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(list(self.pad.adapted_parameters()), max_norm=self.config.pad_grad_clip)
        scaler.step(optim)
        scaler.update()
        return float(loss.item())

    def _rot_step(self, frames: list[dict[str, Tensor]], scaler, optim, device) -> tuple[float, float]:
        # Sample a single angle for the whole mini-batch
        angles = [0, 90, 180, 270]
        angle = angles[torch.randint(0, 4, (1,)).item()]
        label = torch.tensor([angles.index(angle)] * len(frames), device=device)

        # Rotate both views in each frame BEFORE CLIP preprocessing
        rotated_frames: list[dict[str, Tensor]] = []
        for f in frames:
            rf = {}
            # Copy state if present
            if OBS_STATE in f:
                rf[OBS_STATE] = f[OBS_STATE].to(device)
            if OBS_ENV_STATE in f:
                rf[OBS_ENV_STATE] = f[OBS_ENV_STATE].to(device)
            # Rotate per camera
            for cam_key in self.model.image_feature_keys:
                k = f"{OBS_IMAGES}.{cam_key}"
                if k in f:
                    img = f[k].to(device)
                    # rotate each image in batch individually
                    imgs = []
                    for i in range(img.shape[0]):
                        imgs.append(tv_rotate(img[i], angle=angle, interpolation=InterpolationMode.BILINEAR))
                    rf[k] = torch.stack(imgs, dim=0)
            rotated_frames.append(rf)

        # Compute z_fused for rotated frames
        z_list = []
        for rf in rotated_frames:
            enc = self.model._encode_observation_to_encoder_out(rf)
            z_list.append(self.model.encode_fused(enc))
        z = torch.cat(z_list, dim=0)

        # Forward Rot head
        optim.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=self.config.pad_use_amp):
            logits = self.model.rot_head(z)
            loss_rot = F.cross_entropy(logits, label)
            pred = logits.argmax(dim=-1)
            acc = (pred == label).float().mean()
            loss = loss_rot + self.pad.l2_to_base()

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(list(self.pad.adapted_parameters()), max_norm=self.config.pad_grad_clip)
        scaler.step(optim)
        scaler.update()
        return float(loss.item()), float(acc.item())


