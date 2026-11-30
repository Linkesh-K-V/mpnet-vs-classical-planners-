# mpnet_model.py
#
# Architecture:
#   - 4-block CNN (32→64→128→256) with BatchNorm + ResNet skip connections
#   - 6-input state encoder: [current, goal, relative_direction]
#   - 4-layer planner head with Sigmoid output
#   - Kaiming/Xavier weight init
#
# INTERFACE (updated to match train_mpnet.py):
#   forward(map_tensor, state_t)
#     map_tensor : (B, 1, 100, 100)  float32
#     state_t    : (B, 6)            float32  [cx,cy,gx,gy,dx,dy] all ÷ MAP_SIZE
#     returns    : (B, 2)            float32  normalized [0,1]
#
#   predict_pixels(map_tensor, state_t) → (B,2) in pixel coords
#
# CHANGES from original:
#   1. Added MAP_SIZE = 100  (exported constant train_mpnet.py needs)
#   2. Added MPNetLoss       (composite loss train_mpnet.py needs)
#   3. forward() now accepts state_t (B,6) instead of separate current/goal
#      — extracts current_n = state_t[:,:2], goal_n = state_t[:,2:4]
#      — architecture weights are IDENTICAL, only the glue code changed
#   4. Output is normalized [0,1] (Sigmoid already gives this; removed the
#      old * map_size multiply so train_mpnet.py metrics work correctly)

import torch
import torch.nn as nn
import torch.nn.functional as F

MAP_SIZE = 100     # ← exported: train_mpnet.py does `from mpnet_model import MAP_SIZE`


# ── ResidualBlock ─────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


# ── MPNet ─────────────────────────────────────────────────────────────────────
class MPNet(nn.Module):
    """
    Motion Planning Network.

    forward(map_tensor, state_t) → next waypoint NORMALIZED [0,1]
    predict_pixels(...)          → next waypoint in pixels [0,100]

    state_t : (B, 6) = [cx, cy, gx, gy, dx, dy]  all divided by MAP_SIZE
    """

    def __init__(self, map_size=MAP_SIZE):
        super().__init__()
        self.map_size = float(map_size)

        # CNN encoder: 100×100 → 3×3×256
        self.cnn = nn.Sequential(
            # Block 1: 100→50
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 50→25
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 25→12
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 12→6
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Dropout2d(0.2),
        )

        self.res_blocks = nn.Sequential(
            ResBlock(256),
            ResBlock(256),
        )

        self.pool     = nn.AdaptiveAvgPool2d((3, 3))   # → 256×3×3 = 2304
        self.cnn_drop = nn.Dropout(0.3)
        cnn_out       = 256 * 3 * 3                    # 2304

        # State encoder: [cx,cy,gx,gy,dx,dy] all normalized → 256-d
        self.state_enc = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # Planner head: 2560 → 2
        fuse = cnn_out + 256    # 2304 + 256 = 2560
        self.planner = nn.Sequential(
            nn.Linear(fuse, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Sigmoid(),          # output in [0,1] — normalized coords
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, map_tensor: torch.Tensor,
                state_t: torch.Tensor) -> torch.Tensor:
        """
        Args
            map_tensor : (B, 1, 100, 100)  float32
            state_t    : (B, 6)            float32  [cx,cy,gx,gy,dx,dy] ÷ MAP_SIZE
        Returns
            next_pt    : (B, 2)            float32  normalized [0,1]
        """
        # state_t is already normalized — pass directly to state encoder
        state_feat = self.state_enc(state_t)

        # CNN path
        x = self.cnn(map_tensor)
        x = self.res_blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.cnn_drop(x)

        # Fuse and predict
        fused    = torch.cat([x, state_feat], dim=1)
        next_pt  = self.planner(fused)   # Sigmoid → [0,1]

        return next_pt                   # normalized [0,1]

    def predict_pixels(self, map_tensor: torch.Tensor,
                       state_t: torch.Tensor) -> torch.Tensor:
        """Same as forward() but returns pixel coordinates."""
        return self.forward(map_tensor, state_t) * self.map_size


# ── Composite loss ────────────────────────────────────────────────────────────
class MPNetLoss(nn.Module):       # ← exported: train_mpnet.py needs this
    """
    Three-term loss for MPNet training.

    L = w_pos * Huber(pred, target)
      + w_dir * DirectionLoss(pred, target, current)
      + w_prog * ProgressLoss(pred, goal, current)

    All inputs normalized ÷ MAP_SIZE.

    DirectionLoss : 1 - cosine_similarity(pred-current, target-current)
      Penalizes stepping in the wrong direction.

    ProgressLoss  : relu(dist(pred,goal) - dist(current,goal))
      Penalizes regression away from the goal.
    """
    def __init__(self, w_pos: float = 0.6, w_dir: float = 0.3,
                 w_prog: float = 0.1):
        super().__init__()
        self.w_pos  = w_pos
        self.w_dir  = w_dir
        self.w_prog = w_prog

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                state: torch.Tensor) -> tuple:
        """
        Args (all normalized ÷ MAP_SIZE):
            pred   : (B, 2)
            target : (B, 2)
            state  : (B, 6)  [cx,cy,gx,gy,dx,dy]
        Returns
            total_loss : scalar tensor
            parts      : dict {"pos", "dir", "prog"}
        """
        current = state[:, :2]
        goal    = state[:, 2:4]

        # 1. Position — Huber
        pos_loss = F.smooth_l1_loss(pred, target)

        # 2. Direction — cosine between predicted and true displacement
        v_pred   = pred   - current
        v_target = target - current
        eps      = 1e-8
        dot      = (v_pred * v_target).sum(dim=1)
        n_pred   = v_pred.norm(dim=1).clamp(min=eps)
        n_target = v_target.norm(dim=1).clamp(min=eps)
        cos_sim  = dot / (n_pred * n_target)
        mask     = (n_target > 1e-4).float()
        dir_loss = (mask * (1.0 - cos_sim)).mean()

        # 3. Progress — penalize moving away from goal
        dist_before = (goal - current).norm(dim=1)
        dist_after  = (goal - pred).norm(dim=1)
        prog_loss   = F.relu(dist_after - dist_before).mean()

        total = (self.w_pos  * pos_loss
               + self.w_dir  * dir_loss
               + self.w_prog * prog_loss)

        return total, {"pos": pos_loss.item(),
                       "dir": dir_loss.item(),
                       "prog": prog_loss.item()}


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model   = MPNet()
    loss_fn = MPNetLoss()
    n       = sum(p.numel() for p in model.parameters())
    print(f"MPNet params : {n:,}")

    B      = 4
    maps   = torch.zeros(B, 1, MAP_SIZE, MAP_SIZE)
    states = torch.rand(B, 6)
    target = torch.rand(B, 2)

    out = model(maps, states)
    print(f"Output shape : {tuple(out.shape)}  range [{out.min():.3f}, {out.max():.3f}]")

    loss, parts = loss_fn(out, target, states)
    print(f"Loss : {loss.item():.4f}  "
          f"pos={parts['pos']:.4f}  dir={parts['dir']:.4f}  prog={parts['prog']:.4f}")
    print("OK — ready for train_mpnet.py")