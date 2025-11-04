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

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("luckyact")
@dataclass
class LuckyACTConfig(ACTConfig):
    """Configuration for LuckyACT (ACT with a frozen CLIP ViT vision encoder).

    This inherits ACT defaults but replaces the ResNet vision backbone with a
    CLIP ViT encoder. Visual normalization is handled internally to match CLIP
    preprocessing, so the VISUAL normalization mapping defaults to IDENTITY.
    """

    # Vision backbone parameters for CLIP
    clip_model_name: str = "openai/clip-vit-base-patch16"
    clip_image_size: int = 224
    freeze_backbone: bool = True

    # ACT tuning defaults for LuckyACT
    # Use ~1s action chunks by default (assumes ~30 FPS datasets)
    chunk_size: int = 30
    n_action_steps: int = 30
    # Train without CVAE by default as suggested
    use_vae: bool = False
    # Increase LR when scaling batch size (starting point)
    optimizer_lr: float = 5e-5

    # Per-camera adapters (lightweight specialization over shared CLIP)
    per_camera_adapters: bool = True
    adapter_type: str = "bottleneck"  # currently only 'bottleneck' supported
    adapter_reduction: int = 16  # hidden // reduction bottleneck size

    # Override normalization to avoid double-normalization on images
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self):
        # Bypass ACTConfig's ResNet-only assertion while keeping other validations.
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


