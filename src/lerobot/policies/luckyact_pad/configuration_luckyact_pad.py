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

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.luckyact.configuration_luckyact import LuckyACTConfig


@PreTrainedConfig.register_subclass("luckyact_pad")
@dataclass
class LuckyACTPADConfig(LuckyACTConfig):
    """Configuration for LuckyACT-PAD (LuckyACT with Policy Adaptation during Deployment).

    Extends LuckyACT (CLIP ViT vision + ACT) by adding on-device PAD heads (IDM, Rot)
    and adaptation hyperparameters. During PAD, only lightweight modules are updated
    (per-camera adapters + PAD heads), while CLIP and ACT transformer remain frozen.
    """

    # ----- PAD toggles -----
    enable_pad: bool = True
    use_rot_head: bool = True
    use_idm_head: bool = True

    # ----- PAD schedule -----
    pad_trigger_every_steps: int | None = 500
    pad_trigger_every_seconds: float | None = 5.0
    pad_num_cycles: int = 3
    pad_k_idm_steps: int = 6
    pad_k_rot_steps: int = 3
    pad_batch_size: int = 64
    pad_buffer_size: int = 2048

    # ----- PAD optimization -----
    pad_lr_adapters: float = 1e-4
    pad_lr_heads: float = 1e-4
    pad_weight_decay: float = 1e-5
    pad_grad_clip: float = 1.0
    pad_lambda_reg_to_base: float = 1e-4
    pad_use_amp: bool = True
    pad_use_ema: bool = True
    pad_ema_decay: float = 0.99

    # ----- PAD monitoring / safety -----
    # Set thresholds to enable auto-swap to EMA weights if drift spikes or accuracy collapses
    pad_ema_autoswap: bool = False
    pad_drift_autoswap_threshold: float | None = None  # L2 drift (sum of squared diffs) threshold
    pad_rot_min_accuracy: float | None = None  # if provided, swap to EMA when rot acc < threshold

    # Keep LuckyACT visual normalization behavior (CLIP handles visuals)
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self):
        # Reuse LuckyACT validations and ACT constraints
        PreTrainedConfig.__post_init__(self)

        if self.temporal_ensemble_coeff is not None and self.n_action_steps > 1:
            raise NotImplementedError(
                "`n_action_steps` must be 1 when using temporal ensembling. This is "
                "because the policy needs to be queried every step to compute the ensembled action."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.n_obs_steps != 1:
            raise ValueError(
                f"Multiple observation steps not handled yet. Got `nobs_steps={self.n_obs_steps}`"
            )


