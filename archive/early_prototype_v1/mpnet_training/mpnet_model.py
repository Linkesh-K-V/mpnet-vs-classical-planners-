# mpnet_model.py
#
# Improvements over original:
#   1. ResNet-style skip connections  — deeper without vanishing gradients
#   2. BatchNorm after every conv     — stable training, faster convergence
#   3. Dropout                        — prevents overfitting on 1.7M maps
#   4. Richer state encoder           — 6 inputs: current, goal, relative dir
#   5. Larger capacity                — 256-channel CNN, 512-d fusion
#   6. Sigmoid-gated output           — naturally bounds next_state to [0,1]

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# Residual block — same as ResNet-18 building block
# --------------------------------------------------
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
        return self.relu(x + self.block(x))   # skip connection


# --------------------------------------------------
# MPNet
# --------------------------------------------------
class MPNet(nn.Module):
    """
    Input:
        map_tensor : (B, 1, 100, 100)  0=free 1=obstacle
        current    : (B, 2)            pixel coords
        goal       : (B, 2)            pixel coords

    Output:
        next_state : (B, 2)            next waypoint in pixel coords
    """

    def __init__(self, map_size=100):
        super().__init__()
        self.map_size = float(map_size)

        # ── CNN map encoder ──────────────────────────────────────────────────
        # Input: (B, 1, 100, 100)
        self.cnn = nn.Sequential(
            # Block 1: 100→50
            nn.Conv2d(1,  32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 50x50

            # Block 2: 50→25
            nn.Conv2d(32,  64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,  64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 25x25

            # Block 3: 25→12
            nn.Conv2d(64,  128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 12x12

            # Block 4: 12→6
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # 6x6

            nn.Dropout2d(0.2),
        )

        # Two residual blocks at 6x6x256
        self.res_blocks = nn.Sequential(
            ResBlock(256),
            ResBlock(256),
        )

        self.pool = nn.AdaptiveAvgPool2d((3, 3))          # → 256x3x3 = 2304-d
        self.cnn_dropout = nn.Dropout(0.3)

        cnn_out_dim = 256 * 3 * 3   # 2304

        # ── State encoder ────────────────────────────────────────────────────
        # 6 inputs: [current_x, current_y, goal_x, goal_y, rel_x, rel_y]
        # rel = goal - current gives the model direction + distance info
        self.state_encoder = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        # ── Fusion + planner head ─────────────────────────────────────────────
        fuse_dim = cnn_out_dim + 256   # 2304 + 256 = 2560

        self.planner = nn.Sequential(
            nn.Linear(fuse_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Sigmoid(),              # output in [0, 1] — no clamping needed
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

    def forward(self, map_tensor, current, goal):
        # Normalise to [0, 1]
        cur_n  = current / self.map_size
        goal_n = goal    / self.map_size
        rel_n  = goal_n  - cur_n          # direction vector

        # Map features
        x = self.cnn(map_tensor)
        x = self.res_blocks(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.cnn_dropout(x)

        # State features
        state      = torch.cat([cur_n, goal_n, rel_n], dim=1)  # (B, 6)
        state_feat = self.state_encoder(state)

        # Fuse and predict
        fused      = torch.cat([x, state_feat], dim=1)
        next_state = self.planner(fused)    # (B, 2) in [0, 1]

        # Rescale to pixel coords
        return next_state * self.map_size