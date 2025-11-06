## LuckyACT-PAD: Architecture and Rationale

### Overview
- **Goal**: Robustify a Behavior Cloning policy at deployment via Policy Adaptation during Deployment (PAD) using two self-supervised signals: Inverse Dynamics (IDM) and Rotation prediction (RotNet).
- **Backbone**: LuckyACT (ACT Transformer) with a frozen CLIP ViT-B/16 vision encoder and lightweight per-camera adapters.
- **Adapted modules at deployment**: per-camera adapters + IDM head + Rot head. Everything else (CLIP, ACT encoder/decoder, policy head) stays frozen.

### High-level Data Flow
1) Multi-view RGB → CLIP preprocess (resize 224×224 + normalize) → ViT patch tokens per view (drop CLIP CLS).
2) Per-camera adapters (residual MLP bottlenecks) refine patch tokens.
3) 1×1 conv projects tokens to ACT width (D=512); add 2D sinusoidal pos-emb.
4) ACT encoder consumes [latent, (state), image tokens]; its first token acts as fused representation z_fused (B×512).
5) ACT decoder outputs action chunks for offline BC; at deployment, PAD runs in parallel over adapted modules.

---

## Components

### Visual Encoder (Frozen CLIP ViT-B/16)
- **Preprocessing**: bilinear resize to 224×224; normalize to CLIP mean/std: mean=[0.481, 0.458, 0.408], std=[0.269, 0.261, 0.276].
- **Tokens**: last_hidden_state (B, 197, 768); we discard CLIP CLS → 196 patch tokens (14×14).
- **Why CLIP & LayerNorm**: LayerNorm is stable for small online batches; CLIP features transfer well and avoid BN/GN tuning. We freeze to prevent catastrophic forgetting.

### Per-Camera Adapters (Adapted during PAD)
- **Form**: Residual bottleneck MLP per camera on token dimension: Linear(768→48) + ReLU + Linear(48→768), added to input.
- **Why adapters**: Tiny capacity per camera (~74K params) allows adaptation without destabilizing CLIP; camera-specific invariances learned fast.

### Projection + Positional Encoding
- **Projection**: Conv1×1 (768→512) on token grid; keeps spatial structure.
- **2D Pos-Emb**: Sinusoidal 2D positional embedding (D/2 + D/2 for x/y).
- **Why**: Aligns visual tokens to ACT’s model width (D=512) and provides spatial context to the transformer.

### ACT Encoder (Frozen)
- **Inputs**: [latent (zeros when no VAE), robot_state (optional), image tokens from all cameras].
- **Fused representation**: We reuse the first encoder token (latent slot) as z_fused (B×512); this is ACT’s native fusion of state and multi-view visual tokens via self-attention.
- **Why reuse latent token**: Avoids adding new fusion modules; leverages existing, tested fusion while keeping compute low.

### ACT Decoder + Policy Head (Frozen)
- **Decoder**: Cross-attends to encoder outputs from learnable action queries (chunk_size). Uses ReLU MLPs internally.
- **Head**: Linear(D→A) per step to predict action deltas.
- **Why freeze**: Maintain the BC policy behavior; PAD should not change the policy head to avoid drift.

### PAD Heads (Adapted)
- **IDM Head**: MLP with GELU: [2×z_fused + Δproprio] → 512 → 256 → A. Predicts action_t from (z_t, z_{t+1}, Δproprio).
- **Rot Head**: MLP with GELU: z_fused → 256 → 4 logits (0°, 90°, 180°, 270°).
- **Why these heads**: Temporal (IDM) and spatial (RotNet) signals encourage encoder/adapters to learn invariances aligned with control.

---

## Training and Adaptation

### Phase 1: Offline BC (LuckyACT-PAD)
- **Trainable**: ACT encoder/decoder, policy head, per-camera adapters. CLIP is frozen.
- **Loss**: L1 loss on action chunks (matching LuckyACT’s ACT implementation).
- **Why L1**: More robust to outliers than L2 for action regression.

### Phase 2: Deployment PAD (LuckyACT-PAD)
- **Frozen**: CLIP, ACT encoder/decoder, policy head.
- **Adapt**: per-camera adapters + IDM head + Rot head.
- **Buffer**: Rolling deque of transitions (obs_t, action_t, obs_{t+1}); capacity default 2048. Transitions do not cross episodes (reset clears last obs).
- **Trigger**: Every 500 env steps by default (configurable). Seconds-based trigger is a config placeholder (step-based implemented).

#### PAD Cycle (per trigger)
- **IDM Phase** (K_idm=6 steps):
  - Sample B transitions; encode z_t, z_{t+1} via ACT encoder path; Δproprio = p_{t+1}−p_t.
  - Loss: Huber (smooth L1) between a_pred and a_t + L2-to-base regularization.
  - Update: adapters + IDM head via AdamW.
- **Rot Phase** (K_rot=3 steps):
  - Sample B frames; apply same rotation θ∈{0,90,180,270} to all cameras before CLIP preprocess (bilinear).
  - Encode z_fused; Loss: cross-entropy on 4-way logits + L2-to-base.
  - Update: adapters + Rot head via AdamW.
- **EMA**: Exponential moving average of adapted params (decay=0.99). Optional autoswap to EMA when safety thresholds trip.

---

## Objectives, Optimizers, Regularization

### Losses
- **Offline BC**: L1 on actions (masked internally if padding exists in datasets).
- **IDM**: Smooth L1 (Huber) on action prediction a_pred vs a_t. Robust to heavy-tailed errors.
- **Rot**: Cross-entropy over four rotations; encourages spatial invariance.
- **L2-to-base**: λ_reg · Σ‖θ_adapted − θ_base‖² over adapted modules only (adapters + PAD heads). Prevents drift away from BC features.

### Optimizers and Schedules
- **Optimizer**: AdamW with two param groups:
  - adapters @ lr=1e−4
  - heads @ lr=1e−4
- **Weight decay**: 1e−5; **Grad clip**: 1.0; **AMP**: enabled for PAD by default.
- **Why AdamW**: Standard for transformer-like setups; decoupled weight decay; stable for small updates.

### Normalization and Activations
- **Visual normalization**: CLIP mean/std; images scaled to [0,1] if needed.
- **Transformers**: LayerNorm (from CLIP and ACT). ACT FFN uses ReLU as per config.
- **PAD heads**: GELU; Adapters use ReLU (bottleneck activations).
- **Why**: GELU often better for small MLP heads; ReLU in bottlenecks is simple, fast, and sufficient.

---

## Multi-View, State, and Masking
- **Multi-view**: Each camera processed independently by CLIP → adapters → projection. ACT encoder self-attends across all tokens, fusing views implicitly.
- **State**: Robot state (proprio) projected to D=512 and included as a dedicated encoder token. Δproprio used by IDM.
- **Masking**: Offline ACT handles padding masks. In PAD, transitions are from contiguous steps within episodes, avoiding padding.

---

## Metrics and Safety at Deployment
- **Logged per PAD cycle**: drift (L2-to-base raw), IDM loss, Rot loss, Rot accuracy.
- **EMA**: Maintains a shadow copy of adapted params; optional autoswap when:
  - drift > pad_drift_autoswap_threshold, or
  - rot_acc < pad_rot_min_accuracy.
- **Why**: Provides a guardrail against catastrophic adaptation.

---

## Default Hyperparameters (key)
- CLIP: ViT-B/16, frozen; 224×224; patch 16; 196 tokens.
- ACT: dim_model=512, n_heads=8; encoder layers=4; decoder layers=1; dropout=0.1.
- Adapters: reduction=16 (768→48→768), per camera.
- PAD schedule: trigger_every_steps=500; num_cycles=3; K_idm=6; K_rot=3; batch_size=64; buffer_size=2048.
- PAD opt: lr_adapters=1e−4; lr_heads=1e−4; weight_decay=1e−5; grad_clip=1.0; use_amp=True; λ_reg=1e−4; ema_decay=0.99.

---

## Why These Choices
- **Frozen CLIP + adapters**: Strong general-purpose features with minimal train-time compute; LayerNorm avoids BN issues at online batch size 1–2.
- **Reuse ACT fusion**: No extra fusion block; z_fused via latent token is efficient and validated.
- **IDM + Rot**: Complementary temporal & spatial self-supervision signals aligned with control.
- **L1 for BC, Huber for IDM**: Robust to outliers while keeping stable gradients.
- **L2-to-base + EMA**: Constrain adaptation to remain close to BC solution; EMA acts as safety net.

---

## Quick Start
1) Offline BC (most minimal):
   - `--policy.type=luckyact_pad --dataset.repo_id=... --dataset.root=...`
2) Initialize from LuckyACT weights (recommended):
   - Add `--policy.pretrained_path=/path/to/luckyact/checkpoint`
3) Deployment: use `LuckyACTPADPolicy.select_action(...)` in your control loop; PAD runs automatically every `pad_trigger_every_steps` with metrics logged.


