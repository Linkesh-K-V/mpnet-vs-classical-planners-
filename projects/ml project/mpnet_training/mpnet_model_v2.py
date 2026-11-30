# mpnet_model_v4.py
#
# MPNetV4 – larger global feature map, deeper local encoder, increased capacity.

import torch
import torch.nn as nn
import torch.nn.functional as F

MAP_SIZE  = 100
CROP_SIZE = 21    # local window radius 10

# ── ResBlock (unchanged) ─────────────────────────────────────────────────────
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

# ── GlobalEncoder (enlarged feature map) ────────────────────────────────────
class GlobalEncoder(nn.Module):
    """CNN: (B,1,100,100) → (B,1024). Larger output preserves spatial detail."""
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
        # Adaptive pooling to 8x8 instead of 4x4
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.proj = nn.Sequential(
            nn.Linear(256 * 8 * 8, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(self.pool(self.b4(self.b3(self.b2(self.b1(x))))).flatten(1))

# ── LocalEncoder (deeper, with residual) ────────────────────────────────────
class LocalEncoder(nn.Module):
    """(B,1,21,21) → (B,256). Two residual blocks after downsampling."""
    def __init__(self, dropout: float = 0.1):
        super().__init__()

        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
            )

        self.b1   = block(1,  32)   # 21→11
        self.rb1  = ResBlock(32, dropout)
        self.b2   = block(32, 64)   # 11→6
        self.rb2  = ResBlock(64, dropout)
        self.b3   = block(64, 128)  # 6→3
        self.rb3  = ResBlock(128, dropout)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = nn.Sequential(
            nn.Linear(128 * 2 * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = self.b1(x)
        x = self.rb1(x)
        x = self.b2(x)
        x = self.rb2(x)
        x = self.b3(x)
        x = self.rb3(x)
        return self.proj(self.pool(x).flatten(1))

# ── extract_crop (unchanged, vectorized) ────────────────────────────────────
def extract_crop(map_t: torch.Tensor, state_t: torch.Tensor) -> torch.Tensor:
    B, _, H, W = map_t.shape
    half = CROP_SIZE // 2
    padded = F.pad(map_t, (half, half, half, half), mode='constant', value=1.0)
    PH, PW = H + 2*half, W + 2*half

    cx_px = (state_t[:, 0] * MAP_SIZE).clamp(0.0, float(W-1))
    cy_px = (state_t[:, 1] * MAP_SIZE).clamp(0.0, float(H-1))

    offsets = torch.arange(CROP_SIZE, dtype=torch.float32, device=map_t.device)
    x_coords = cx_px.unsqueeze(1) + offsets.unsqueeze(0)   # (B,21)
    y_coords = cy_px.unsqueeze(1) + offsets.unsqueeze(0)

    x_norm = x_coords / (PW - 1.0) * 2.0 - 1.0
    y_norm = y_coords / (PH - 1.0) * 2.0 - 1.0

    grid_x = x_norm.unsqueeze(1).expand(B, CROP_SIZE, CROP_SIZE)
    grid_y = y_norm.unsqueeze(2).expand(B, CROP_SIZE, CROP_SIZE)
    grid = torch.stack([grid_x, grid_y], dim=-1)

    crops = F.grid_sample(padded, grid, mode='nearest', align_corners=True, padding_mode='border')
    return crops

# ── StateEncoder (unchanged) ────────────────────────────────────────────────
class StateEncoder(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.LayerNorm(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.LayerNorm(256), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

# ── PlannerHead (input dim increased) ───────────────────────────────────────
class PlannerHead(nn.Module):
    def __init__(self, in_dim: int = 1024+256+256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.LayerNorm(1024), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2),
            nn.Tanh(),
        )
    def forward(self, x): return self.net(x)

# ── MPNet V4 ────────────────────────────────────────────────────────────────
class MPNet(nn.Module):
    MAX_STEP: float = 15.0

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.global_enc = GlobalEncoder(dropout)
        self.local_enc  = LocalEncoder(dropout)
        self.state_enc  = StateEncoder(dropout)
        self.head       = PlannerHead(in_dim=1024+256+256, dropout=dropout)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, map_t, state_t):
        scale = self.MAX_STEP / MAP_SIZE
        crop_t = extract_crop(map_t, state_t)               # (B,1,21,21)
        gf = self.global_enc(map_t)                          # (B,1024)
        lf = self.local_enc(crop_t)                          # (B,256)
        sf = self.state_enc(state_t)                         # (B,256)
        delta = self.head(torch.cat([gf, lf, sf], dim=1))   # (B,2) tanh
        current = state_t[:, :2]
        next_pt = torch.clamp(current + delta * scale, 0.0, 1.0)
        return next_pt

    def predict_pixels(self, map_t, state_t):
        return self.forward(map_t, state_t) * MAP_SIZE

# ── Loss (same as before, optionally add collision penalty) ─────────────────
class MPNetLoss(nn.Module):
    def __init__(self, w_pos=0.6, w_dir=0.3, w_prog=0.1, w_coll=0.0):
        super().__init__()
        self.w_pos = w_pos; self.w_dir = w_dir; self.w_prog = w_prog; self.w_coll = w_coll

    def forward(self, pred, target, state, map_t=None):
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

        # Optional collision penalty (requires map_t and differentiable collision check)
        if self.w_coll > 0 and map_t is not None:
            coll_loss = self._collision_penalty(pred, current, map_t)
            total = total + self.w_coll * coll_loss

        return total, {"pos": pos_loss.item(), "dir": dir_loss.item(),
                       "prog": prog_loss.item()}

    def _collision_penalty(self, pred, current, map_t):
        """Approximate collision penalty: sample occupancy at predicted point."""
        B = pred.size(0)
        # Convert normalized coords to pixel indices (round)
        px = (pred[:, 0] * MAP_SIZE).long().clamp(0, MAP_SIZE-1)
        py = (pred[:, 1] * MAP_SIZE).long().clamp(0, MAP_SIZE-1)
        # Get occupancy (1=obstacle, 0=free) – map_t is (B,1,H,W)
        occ = map_t[torch.arange(B), 0, py, px]   # (B,)
        # Penalize if predicted point is inside obstacle
        return occ.mean()