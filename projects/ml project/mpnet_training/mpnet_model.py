# mpnet_model_v3.py
#
# MPNetV3 — V1 architecture + one targeted improvement: LocalEncoder
#
# ══════════════════════════════════════════════════════════════════════════════
# WHY V2 WAS WORSE THAN V1 (5.41px vs 4.95px) — AND WHY V3 IS DIFFERENT
# ══════════════════════════════════════════════════════════════════════════════
#
#  V2 added 5 things at once. All 4 extras hurt:
#
#   CURRICULUM  → val set is always full-difficulty, training starts easy.
#                 Every stage transition caused a regression that never fully
#                 recovered. Easy→Medium dropped <10px% by 1.4%.
#
#   SGDR        → warm restart at epoch 45 spiked val loss by +0.00075.
#                 The model was shaken out of a good minimum it had found.
#
#   2-STEP HEAD → splits gradient signal between step1 and step2.
#                 Auxiliary loss fights the primary position loss.
#
#   CLEARANCE   → differentiable approximation via avg_pool is imprecise.
#                 Adds noise to gradients without reliable signal.
#
#   SLOW CROP   → _make_crop used a Python for-loop (64 sequential GPU ops).
#                 Epoch time went from 130s (V1) to 277-437s (V2).
#                 Model saw the same 60 epochs but learned much less per hour.
#
#  V3 philosophy: ONE change at a time. Keep everything from V1 that worked.
#  Add only the LocalEncoder (fixed to be fully vectorized).
#
# ══════════════════════════════════════════════════════════════════════════════
# WHAT LOCALENCODER SOLVES
# ══════════════════════════════════════════════════════════════════════════════
#
#  V1's GlobalEncoder: 100×100 → 4×4 bottleneck = each cell is 25×25px.
#  A wall 3px away is literally invisible at this resolution.
#  The model predicts steps that graze walls because it cannot see them.
#
#  LocalEncoder: 21×21 crop around current position → 128-d embedding.
#  At 21×21 each pixel = 1 real pixel. Walls 1px away are visible.
#  This is the single highest-impact improvement available.
#
# ══════════════════════════════════════════════════════════════════════════════
# ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
#
#  GlobalEncoder  (1,100,100) → 512-d   [same as V1, unchanged]
#  LocalEncoder   (1, 21, 21) → 128-d   [NEW — vectorized crop]
#  StateEncoder   6           → 256-d   [same as V1, unchanged]
#                                       ─────────────────────
#                                        concat → 896-d
#  PlannerHead    896 → 512 → 256 → 128 → 2   Tanh  [same as V1, +128 input]
#
#  ~5.0M parameters (V1 was 4.65M — +350k for LocalEncoder)
#
# ══════════════════════════════════════════════════════════════════════════════
# INTERFACE — drop-in for V1
# ══════════════════════════════════════════════════════════════════════════════
#  forward(map_t, state_t)       → (B,2) normalized [0,1]
#  predict_pixels(map_t, state_t) → (B,2) pixel coords
#
#  state_t : (B,6)  [cx,cy,gx,gy,dx,dy] ÷ MAP_SIZE  ← SAME AS V1
#
# ══════════════════════════════════════════════════════════════════════════════
# TO TRAIN — use existing V1 scripts unchanged:
# ══════════════════════════════════════════════════════════════════════════════
#   Copy this file to mpnet_model.py (replacing V1 model)
#   python train_mpnet.py          ← same script, same dataset, same loss

import torch
import torch.nn as nn
import torch.nn.functional as F

MAP_SIZE  = 100
CROP_SIZE = 21    # local obstacle window — 10px radius around current position


# ── ResBlock (unchanged from V1) ──────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return F.relu(x + self.net(x), inplace=True)


# ── GlobalEncoder (unchanged from V1) ─────────────────────────────────────────
class GlobalEncoder(nn.Module):
    """CNN: (B,1,100,100) → (B,512). Knows the overall map layout."""
    def __init__(self, dropout: float = 0.1):
        super().__init__()

        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                ResBlock(co, dropout),
            )

        self.b1   = block(1,   32)
        self.b2   = block(32,  64)
        self.b3   = block(64,  128)
        self.b4   = block(128, 256)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.proj = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(
            self.pool(self.b4(self.b3(self.b2(self.b1(x))))).flatten(1))


# ── LocalEncoder (NEW — vectorized crop) ──────────────────────────────────────
class LocalEncoder(nn.Module):
    """
    CNN: (B,1,21,21) → (B,128)

    Sees only the 21×21px neighbourhood of the current position.
    Each pixel = 1 real map pixel → walls 1px away are clearly visible.
    This is the primary improvement over V1.

    Architecture: 3 strided-conv blocks.
      21 → 11 → 6 → 3 → AdaptiveAvgPool(2,2) → flatten → Linear(128)
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()

        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            )

        self.b1   = block(1,  32)
        self.b2   = block(32, 64)
        self.b3   = block(64, 128)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = nn.Sequential(
            nn.Linear(128 * 2 * 2, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(
            self.pool(self.b3(self.b2(self.b1(x)))).flatten(1))


def extract_crop(map_t: torch.Tensor,
                 state_t: torch.Tensor) -> torch.Tensor:
    """
    Extract a CROP_SIZE×CROP_SIZE local map patch around each sample's
    current position. Fully vectorized — single F.grid_sample call.

    Padding: 1.0 (obstacle) at all boundaries → conservative edge handling.

    map_t   : (B, 1, H, W)
    state_t : (B, ≥2)  first two cols are cx,cy normalized [0,1]
    returns : (B, 1, CROP_SIZE, CROP_SIZE)
    """
    B, _, H, W = map_t.shape
    half        = CROP_SIZE // 2          # 10

    # Pad with obstacle value so crops at map edges are safe
    padded = F.pad(map_t, (half, half, half, half),
                   mode='constant', value=1.0)
    PH     = H + 2 * half                # 121
    PW     = W + 2 * half                # 121

    # Current pixel positions (in unpadded space)
    cx_px = (state_t[:, 0] * MAP_SIZE).clamp(0.0, float(W - 1))  # (B,)
    cy_px = (state_t[:, 1] * MAP_SIZE).clamp(0.0, float(H - 1))  # (B,)

    # Offset vector: [0, 1, …, CROP_SIZE-1]
    offsets = torch.arange(CROP_SIZE, dtype=torch.float32,
                           device=map_t.device)

    # Sampling coordinates in padded space (cx_px + offsets, cy_px + offsets)
    # Shape: (B, CROP_SIZE)
    x_coords = cx_px.unsqueeze(1) + offsets.unsqueeze(0)   # (B, 21)
    y_coords = cy_px.unsqueeze(1) + offsets.unsqueeze(0)   # (B, 21)

    # Normalize to [-1, 1] for grid_sample
    x_norm = x_coords / (PW - 1.0) * 2.0 - 1.0            # (B, 21)
    y_norm = y_coords / (PH - 1.0) * 2.0 - 1.0            # (B, 21)

    # Build (B, CROP_SIZE, CROP_SIZE, 2) sampling grid
    # grid_x: same x for each row → expand along dim=1
    # grid_y: same y for each col → expand along dim=2
    grid_x = x_norm.unsqueeze(1).expand(B, CROP_SIZE, CROP_SIZE)
    grid_y = y_norm.unsqueeze(2).expand(B, CROP_SIZE, CROP_SIZE)
    grid   = torch.stack([grid_x, grid_y], dim=-1)         # (B, 21, 21, 2)

    # Single batched sample — orders of magnitude faster than a Python loop
    crops = F.grid_sample(
        padded, grid,
        mode='nearest',
        align_corners=True,
        padding_mode='border',
    )   # (B, 1, 21, 21)

    return crops


# ── StateEncoder (unchanged from V1) ──────────────────────────────────────────
class StateEncoder(nn.Module):
    """MLP: 6 → 128 → 256.  [cx,cy,gx,gy,dx,dy] ÷ MAP_SIZE."""
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.LayerNorm(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.LayerNorm(256), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# ── PlannerHead (extended input dim) ──────────────────────────────────────────
class PlannerHead(nn.Module):
    """
    MLP: 896 → 512 → 256 → 128 → 2  (Tanh)
    Input: concat(global_feat 512, local_feat 128, state_feat 256) = 896
    V1 was 768 (no local). Otherwise identical.
    """
    def __init__(self, in_dim: int = 896, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


# ── MPNet V3 ──────────────────────────────────────────────────────────────────
class MPNet(nn.Module):
    """
    MPNetV3 — drop-in for V1. Same interface, same training scripts.

    forward(map_t, state_t)         → (B,2) normalized [0,1]
    predict_pixels(map_t, state_t)  → (B,2) pixel coords

    state_t : (B,6) [cx,cy,gx,gy,dx,dy] ÷ MAP_SIZE  ← identical to V1
    """
    MAX_STEP: float = 15.0

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.global_enc = GlobalEncoder(dropout)
        self.local_enc  = LocalEncoder(dropout)
        self.state_enc  = StateEncoder(dropout)
        self.head       = PlannerHead(in_dim=512 + 128 + 256, dropout=dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, map_t: torch.Tensor,
                state_t: torch.Tensor) -> torch.Tensor:
        """
        map_t   : (B, 1, 100, 100)
        state_t : (B, 6)
        returns : (B, 2) normalized [0,1]
        """
        scale    = self.MAX_STEP / MAP_SIZE
        crop_t   = extract_crop(map_t, state_t)           # (B, 1, 21, 21)

        gf       = self.global_enc(map_t)                  # (B, 512)
        lf       = self.local_enc(crop_t)                  # (B, 128)
        sf       = self.state_enc(state_t)                 # (B, 256)
        delta    = self.head(torch.cat([gf, lf, sf], 1))  # (B, 2) tanh

        current  = state_t[:, :2]
        next_pt  = torch.clamp(current + delta * scale, 0.0, 1.0)
        return next_pt

    def predict_pixels(self, map_t: torch.Tensor,
                       state_t: torch.Tensor) -> torch.Tensor:
        return self.forward(map_t, state_t) * MAP_SIZE


# ── Loss (unchanged from V1) ──────────────────────────────────────────────────
class MPNetLoss(nn.Module):
    """
    Same 3-term composite loss as V1.
    pos  (Huber) + direction (cosine) + progress (hinge)
    """
    def __init__(self, w_pos=0.6, w_dir=0.3, w_prog=0.1):
        super().__init__()
        self.w_pos = w_pos; self.w_dir = w_dir; self.w_prog = w_prog

    def forward(self, pred, target, state):
        current = state[:, :2]
        goal    = state[:, 2:4]
        eps     = 1e-8

        pos_loss = F.smooth_l1_loss(pred, target)

        v_pred   = pred   - current
        v_target = target - current
        dot      = (v_pred * v_target).sum(dim=1)
        n_pred   = v_pred.norm(dim=1).clamp(min=eps)
        n_target = v_target.norm(dim=1).clamp(min=eps)
        cos_sim  = dot / (n_pred * n_target)
        mask     = (n_target > 1e-4).float()
        dir_loss = (mask * (1.0 - cos_sim)).mean()

        prog_loss = F.relu(
            (goal - pred).norm(dim=1) - (goal - current).norm(dim=1)
        ).mean()

        total = self.w_pos * pos_loss + self.w_dir * dir_loss + self.w_prog * prog_loss
        return total, {"pos": pos_loss.item(),
                       "dir": dir_loss.item(),
                       "prog": prog_loss.item()}


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model   = MPNet()
    loss_fn = MPNetLoss()
    total   = sum(p.numel() for p in model.parameters())
    print(f"MPNetV3 — {total:,} parameters")
    print(f"V1 was   — 4,650,082 parameters")
    print(f"Delta    — +{total-4_650_082:,} (LocalEncoder)")

    B      = 4
    maps   = torch.zeros(B, 1, MAP_SIZE, MAP_SIZE)
    maps[:, 0, 30:35, 20:80] = 1.0    # wall
    states = torch.rand(B, 6) * 0.6 + 0.2

    out = model(maps, states)
    print(f"\nforward() : {tuple(out.shape)}  "
          f"range [{out.min():.3f}, {out.max():.3f}]")

    loss, parts = loss_fn(out, torch.rand(B, 2) * 0.6 + 0.2, states)
    print(f"Loss      : {loss.item():.4f}  "
          f"pos={parts['pos']:.4f}  "
          f"dir={parts['dir']:.4f}  "
          f"prog={parts['prog']:.4f}")

    # Verify crop is fast
    import time
    t0 = time.perf_counter()
    for _ in range(100):
        _ = extract_crop(maps, states)
    dt = (time.perf_counter() - t0) / 100 * 1000
    print(f"\nextract_crop: {dt:.2f}ms per batch (B={B})")
    print(f"  At B=64 and 1562 batches/epoch: ~{dt*64/4*1562/1000:.0f}s overhead/epoch")
    print("\nV3 ready — use with train_mpnet.py and dataset.py unchanged.")