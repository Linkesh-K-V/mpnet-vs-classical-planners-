# dataset_v2.py
#
# Upgraded dataset for MPNetV2 training.
#
# NEW vs dataset.py (V1):
#   1. CURRICULUM LEARNING
#      Epochs 1-15:  easy   (sg_dist  40-65px)  → model learns basic motion
#      Epochs 16-35: medium (sg_dist  40-100px) → adds complex routes
#      Epochs 36+:   all    (sg_dist  40-140px) → full difficulty range
#      Each stage builds on the previous — model is never overwhelmed.
#
#   2. 8-WAY AUGMENTATION (vs 4-way in V1)
#      V1: 0°, 90°, 180°, 270°
#      V2: + 45°, 135°, 225°, 315°  — paths at diagonal angles now covered
#      Implementation: 45° rotation via scipy or torch affine transform
#
#   3. 7-FEATURE STATE VECTOR (vs 6 in V1)
#      [cx,cy,gx,gy,dx,dy,dist] — explicit distance feature added
#
#   4. STEP2 TARGET
#      Each sample returns (target1, target2):
#        target1 = path[wp_i + 1]  (same as V1)
#        target2 = path[wp_i + 2]  (one more step ahead, for 2-step loss)
#      target2 is zero if wp_i+2 doesn't exist (handled by loss)

import os
import glob
import math
import random
import pickle
import warnings
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MAP_SIZE          = 100
CROP_SIZE         = 21
SAMPLES_PER_EPOCH = 100_000
INDEX_FILENAME    = ".mpnet_index_v2.pkl"

# Curriculum difficulty bands (by start-goal distance in pixels)
CURRICULUM = [
    (1,  15,  40,  65),   # stage 1: epochs  1-15  easy
    (16, 35,  40, 100),   # stage 2: epochs 16-35  medium
    (36, 999, 40, 999),   # stage 3: epochs 36+    all
]


def curriculum_range(epoch: int) -> Tuple[float, float]:
    """Return (min_dist, max_dist) for this epoch's curriculum stage."""
    for start, end, lo, hi in CURRICULUM:
        if start <= epoch <= end:
            return float(lo), float(hi)
    return 40.0, 999.0


# ── Augmentation (8-way) ─────────────────────────────────────────────────────
def _rot45_grid(grid: torch.Tensor, pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Rotate map and points by 45°.
    Uses affine warp (bilinear) — map becomes slightly blurred but
    obstacle patterns rotate correctly. Coords rotated analytically.
    """
    S   = float(MAP_SIZE)
    cx, cy = S / 2.0, S / 2.0

    angle = math.pi / 4.0
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    # Affine matrix for grid_sample (inverse rotation)
    theta = torch.tensor([[cos_a, sin_a, 0.0],
                           [-sin_a, cos_a, 0.0]], dtype=torch.float32)
    theta = theta.unsqueeze(0)   # (1,2,3)

    # grid is (1,H,W), add batch dim
    g = grid.unsqueeze(0)
    aff_grid = F.affine_grid(theta, g.shape, align_corners=False)
    rotated  = F.grid_sample(g, aff_grid, mode='nearest', align_corners=False,
                              padding_mode='border').squeeze(0)

    # Rotate points around center
    new_pts = pts.clone()
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    new_pts[:, 0] = cx + dx * cos_a - dy * sin_a
    new_pts[:, 1] = cy + dx * sin_a + dy * cos_a
    new_pts = new_pts.clamp(0.0, S - 1.0)

    return rotated, new_pts


def _augment(grid: torch.Tensor, pts: torch.Tensor,
             aug_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    8 augmentations: 0-3 are axis-aligned (same as V1), 4-7 add 45° steps.
    aug_id 0-7.
    grid : (1, H, W)
    pts  : (N, 2) pixel coordinates
    """
    S = float(MAP_SIZE)
    g = grid.clone()
    p = pts.clone()

    # Base: axis-aligned (0=identity,1=hflip,2=vflip,3=rot90)
    if aug_id in (1, 5):                 # h-flip (mirror x)
        g = torch.flip(g, dims=[2])
        p[:, 0] = S - 1.0 - p[:, 0]

    if aug_id in (2, 6):                 # v-flip (mirror y)
        g = torch.flip(g, dims=[1])
        p[:, 1] = S - 1.0 - p[:, 1]

    if aug_id in (3, 7):                 # rot90 CCW
        g = torch.flip(g.squeeze(0).T.unsqueeze(0), dims=[1])
        nx = p[:, 1].clone()
        ny = S - 1.0 - p[:, 0]
        p  = torch.stack([nx, ny], dim=1)

    # Additional 45° rotation for aug_ids 4-7
    if aug_id >= 4:
        g, p = _rot45_grid(g, p)

    return g, p


# ── Build / load index ────────────────────────────────────────────────────────
def _build_index(data_dir: str) -> dict:
    """Scan all .pt files, record (file_idx, wp_idx, sg_dist) per sample."""
    files    = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
    all_files, all_samples = [], []

    print(f"  Building V2 index for {len(files):,} files", end="", flush=True)
    for fidx, fp in enumerate(files):
        if fidx % 50000 == 0:
            print(".", end="", flush=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = torch.load(fp, map_location="cpu", weights_only=True)
            path = data.get("path")
            if path is None or path.ndim != 2 or path.shape[0] < 2:
                continue
            start = data.get("start")
            goal  = data.get("goal")
            if start is None or goal is None:
                sg_dist = 60.0  # fallback
            else:
                sg_dist = float(torch.dist(start.float(), goal.float()).item())

            n_pts = path.shape[0]
            all_files.append(fp)
            fid = len(all_files) - 1
            for wp in range(n_pts - 1):
                all_samples.append((fid, wp, sg_dist))
        except Exception:
            continue

    print(f" done. {len(all_samples):,} samples.")
    return {"files": all_files, "samples": all_samples}


def load_or_build_index(data_dir: str, force_rebuild: bool = False) -> dict:
    idx_path = os.path.join(data_dir, INDEX_FILENAME)
    if not force_rebuild and os.path.exists(idx_path):
        print(f"  Loading V2 index from {idx_path} ...", end=" ", flush=True)
        with open(idx_path, "rb") as f:
            idx = pickle.load(f)
        print(f"done. {len(idx['samples']):,} samples.")
        return idx
    idx = _build_index(data_dir)
    os.makedirs(data_dir, exist_ok=True)
    with open(idx_path, "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  V2 index saved → {idx_path}")
    return idx


# ── Dataset ───────────────────────────────────────────────────────────────────
class MPNetDatasetV2(Dataset):
    """
    V2 dataset with curriculum support and 7-feature state vector.
    Call resample(epoch) at the start of each epoch to refresh samples
    and apply the correct curriculum difficulty range.
    """
    def __init__(self, file_list: List[str],
                 all_samples: List[Tuple],   # (file_idx, wp_idx, sg_dist)
                 n_per_epoch: int,
                 augment: bool = True,
                 seed: int = 42,
                 fixed: bool = False):
        self.files       = file_list
        self.all_samples = all_samples
        self.n_per_epoch = n_per_epoch
        self.do_aug      = augment
        self.rng         = random.Random(seed)
        self.fixed       = fixed
        self.current     = []
        self.resample(1)    # default: epoch 1 = easy stage

    def resample(self, epoch: int):
        """
        Refresh the sample pool for this epoch.
        Applies curriculum filtering: only samples in the correct sg_dist range.
        """
        lo, hi = curriculum_range(epoch)

        # Filter by curriculum difficulty
        eligible = [s for s in self.all_samples if lo <= s[2] <= hi]

        if not eligible:
            eligible = self.all_samples   # fallback

        if self.fixed:
            rng = random.Random(0)
        else:
            rng = random.Random(self.rng.randint(0, 2**31))

        n = min(self.n_per_epoch, len(eligible))
        self.current = rng.sample(eligible, n)

        stage = "easy" if hi <= 65 else ("medium" if hi <= 100 else "all")
        print(f"    Curriculum stage={stage}  "
              f"dist=[{lo:.0f},{hi:.0f}px]  "
              f"eligible={len(eligible):,}  "
              f"sampled={n:,}", flush=True)

    def __len__(self):
        return len(self.current)

    def __getitem__(self, idx: int):
        file_idx, wp_i, _ = self.current[idx]
        fp = self.files[file_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = torch.load(fp, map_location="cpu", weights_only=True)

        grid = data["map"].float().unsqueeze(0)   # (1,100,100)
        goal = data["goal"].float()               # (2,) pixels
        path = data["path"].float()               # (N,2) pixels

        n_pts = path.shape[0]
        wp_i  = min(wp_i, n_pts - 2)

        # Stack coords: [current, goal, t1, t2]
        t2   = path[min(wp_i + 2, n_pts - 1)]   # step2 target (may equal t1)
        pts  = torch.stack([path[wp_i], goal, path[wp_i+1], t2])  # (4,2)

        # Augment
        aug_id = random.randint(0, 7) if self.do_aug else 0
        grid, pts = _augment(grid, pts, aug_id)

        S = float(MAP_SIZE)
        current = pts[0]
        goal_pt = pts[1]
        t1_pt   = pts[2]
        t2_pt   = pts[3]

        cx, cy = current[0].item()/S, current[1].item()/S
        gx, gy = goal_pt[0].item()/S, goal_pt[1].item()/S
        t1x,t1y= t1_pt[0].item()/S,   t1_pt[1].item()/S
        t2x,t2y= t2_pt[0].item()/S,   t2_pt[1].item()/S
        dx, dy = gx - cx, gy - cy
        dist   = math.hypot(dx, dy)

        state_t   = torch.tensor([cx,cy,gx,gy,dx,dy,dist], dtype=torch.float32)
        target1_t = torch.tensor([t1x, t1y],               dtype=torch.float32)
        # target2 = zero vector if wp_i+2 == wp_i+1 (last step)
        if wp_i + 2 >= n_pts:
            target2_t = torch.zeros(2, dtype=torch.float32)
        else:
            target2_t = torch.tensor([t2x, t2y], dtype=torch.float32)

        return grid, state_t, target1_t, target2_t


# ── Make splits ───────────────────────────────────────────────────────────────
def make_splits(data_dir: str,
                val_fraction: float = 0.15,
                seed: int = 42,
                samples_per_epoch: int = SAMPLES_PER_EPOCH,
                force_rebuild_index: bool = False,
                ) -> Tuple[MPNetDatasetV2, MPNetDatasetV2]:
    """
    Build train and val V2 datasets (file-level split).
    """
    idx     = load_or_build_index(data_dir, force_rebuild=force_rebuild_index)
    files   = idx["files"]
    samples = idx["samples"]

    n_files = len(files)
    rng     = random.Random(seed)
    order   = list(range(n_files)); rng.shuffle(order)
    n_val   = max(1, int(n_files * val_fraction))
    val_fids   = set(order[:n_val])
    train_fids = set(order[n_val:])

    train_samples = [s for s in samples if s[0] in train_fids]
    val_samples   = [s for s in samples if s[0] in val_fids]

    max_val = min(len(val_samples), 20_000)

    print(f"\n  Files   : {len(train_fids):,} train / {len(val_fids):,} val")
    print(f"  Samples : {len(train_samples):,} train / {len(val_samples):,} val")

    train_ds = MPNetDatasetV2(files, train_samples, samples_per_epoch,
                              augment=True,  seed=seed)
    val_ds   = MPNetDatasetV2(files, val_samples,   max_val,
                              augment=False, seed=seed, fixed=True)
    return train_ds, val_ds


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data/rrt_star"
    tr, va = make_splits(d)
    print(f"\nTrain size (epoch 1): {len(tr)}")
    g, s, t1, t2 = tr[0]
    print(f"map={tuple(g.shape)}  state={s.tolist()}")
    print(f"target1={t1.tolist()}  target2={t2.tolist()}")

    print("\nResample to epoch 20 (medium):")
    tr.resample(20)
    print(f"  Size: {len(tr)}")

    print("\nResample to epoch 40 (all):")
    tr.resample(40)
    print(f"  Size: {len(tr)}")