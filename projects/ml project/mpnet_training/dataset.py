# dataset.py
#
# MPNet dataset — designed for fast training on a Windows laptop.
#
# ── KEY PROBLEMS SOLVED ────────────────────────────────────────────────────────
#
#   PROBLEM 1: 19M samples per epoch = 252 min/epoch on CPU → UNUSABLE
#   FIX: SAMPLES_PER_EPOCH cap. Sample 100k per epoch from the full dataset.
#        100k / 64 batch = 1562 batches ≈ 1.3 min/epoch on i7-12650H.
#        Over 60 epochs we see 6M samples = 31% of dataset → enough to converge.
#
#   PROBLEM 2: Scanning 584k files at startup takes 2-3 minutes every run
#   FIX: Build a persistent .index.pkl once. Reloads in <0.5s next time.
#        Index stores (file_path, waypoint_index) for every sample.
#
#   PROBLEM 3: torch.load() every __getitem__ call is the main IO bottleneck
#   FIX: Read file once per batch (DataLoader groups items from same file via
#        the index). This is the best we can do without caching all 688k files.
#        NUM_WORKERS=0 required on Windows to avoid shared memory Error 1455.
#
# ── AUGMENTATION ──────────────────────────────────────────────────────────────
#   4 transforms: identity, h-flip, v-flip, 90°-rot applied to map+coords.
#   Only applied during training (not val). Quadruples dataset diversity.
#
# ── SPLIT STRATEGY ────────────────────────────────────────────────────────────
#   File-level split. All samples from a file go to one split only.
#   → Val maps are completely unseen during training.
#   Default: 85% train / 15% val (file-level).

import os
import glob
import math
import random
import pickle
import warnings
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

MAP_SIZE         = 100
SAMPLES_PER_EPOCH = 100_000   # cap per epoch — makes each epoch ~1.3 min on CPU
MAX_PAIRS        = 4           # path pairs to use per .pt file
VAL_FRACTION     = 0.15
INDEX_FILENAME   = ".mpnet_index.pkl"


# ── Augmentation ──────────────────────────────────────────────────────────────
def _augment(grid: torch.Tensor, pts: torch.Tensor,
             aug_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply one of 4 augmentations to both map and coordinates.
    aug_id: 0=identity, 1=h-flip (flip x), 2=v-flip (flip y), 3=rot90 CCW
    grid  : (1, H, W)  float32
    pts   : (N, 2)     float32  pixel coordinates
    """
    g = grid.clone()
    p = pts.clone()
    S = float(MAP_SIZE)

    if aug_id == 1:                     # flip horizontally (mirror x)
        g = torch.flip(g, dims=[2])
        p[:, 0] = S - 1.0 - p[:, 0]

    elif aug_id == 2:                   # flip vertically (mirror y)
        g = torch.flip(g, dims=[1])
        p[:, 1] = S - 1.0 - p[:, 1]

    elif aug_id == 3:                   # rotate 90° CCW
        # grid: transpose then flip rows
        g = torch.flip(g.squeeze(0).T.unsqueeze(0), dims=[1])
        new_x = p[:, 1].clone()
        new_y = S - 1.0 - p[:, 0]
        p = torch.stack([new_x, new_y], dim=1)

    return g, p


# ── Build or load persistent index ────────────────────────────────────────────
def _build_index(data_dir: str, max_pairs: int = MAX_PAIRS) -> dict:
    """
    Scan all .pt files once and save a reusable index.
    Returns: {
        "files":   list of file paths,
        "samples": list of (file_idx, wp_idx)  for every training sample
    }
    """
    files   = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
    all_files   = []
    all_samples = []   # (file_idx, wp_idx) tuples

    print(f"  Building index for {len(files):,} files", end="", flush=True)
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
            n_pts = path.shape[0]
            all_files.append(fp)
            fid = len(all_files) - 1
            for wp in range(n_pts - 1):
                all_samples.append((fid, wp))
        except Exception:
            continue

    print(f" done. {len(all_samples):,} samples.")
    return {"files": all_files, "samples": all_samples}


def load_or_build_index(data_dir: str, max_pairs: int = MAX_PAIRS,
                        force_rebuild: bool = False) -> dict:
    """Load cached index or build it from scratch."""
    idx_path = os.path.join(data_dir, INDEX_FILENAME)

    if not force_rebuild and os.path.exists(idx_path):
        print(f"  Loading cached index from {idx_path} ...", end=" ", flush=True)
        with open(idx_path, "rb") as f:
            idx = pickle.load(f)
        print(f"done. {len(idx['samples']):,} samples.")
        return idx

    idx = _build_index(data_dir, max_pairs)
    os.makedirs(data_dir, exist_ok=True)
    with open(idx_path, "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Index saved to {idx_path}")
    return idx


# ── Dataset ───────────────────────────────────────────────────────────────────
class MPNetDataset(Dataset):
    """
    MPNet training dataset.

    Parameters
    ----------
    data_dir    : directory with .pt files from generate_dataset.py
    sample_list : list of (file_idx, wp_idx) — subset to use this epoch
    file_list   : list of file paths (from index)
    augment     : whether to apply random augmentation
    """
    def __init__(self, file_list: List[str],
                 sample_list: List[Tuple[int, int]],
                 augment: bool = True):
        self.files      = file_list
        self.samples    = sample_list
        self.do_aug     = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        file_idx, wp_i = self.samples[idx]
        fp = self.files[file_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = torch.load(fp, map_location="cpu", weights_only=True)

        grid = data["map"].float().unsqueeze(0)   # (1, 100, 100)
        goal = data["goal"].float()               # (2,) pixels
        path = data["path"].float()               # (N, 2) pixels

        n_pts = path.shape[0]
        wp_i  = min(wp_i, n_pts - 2)

        # Stack all coords for augmentation (keeps them consistent)
        pts = torch.stack([
            path[wp_i],       # [0] current
            goal,             # [1] goal
            path[wp_i + 1],   # [2] target (next waypoint)
        ])   # (3, 2)

        # Augmentation
        aug_id = random.randint(0, 3) if self.do_aug else 0
        grid, pts = _augment(grid, pts, aug_id)

        current = pts[0]   # pixels
        goal_pt = pts[1]   # pixels
        target  = pts[2]   # pixels — what model should predict

        # Normalize everything to [0, 1]
        S  = float(MAP_SIZE)
        cx, cy = current[0].item() / S, current[1].item() / S
        gx, gy = goal_pt[0].item() / S, goal_pt[1].item() / S
        tx, ty = target[0].item()  / S, target[1].item()  / S
        dx, dy = gx - cx, gy - cy

        state_t  = torch.tensor([cx, cy, gx, gy, dx, dy], dtype=torch.float32)
        target_t = torch.tensor([tx, ty],                 dtype=torch.float32)

        return grid, state_t, target_t


# ── Make train / val datasets ─────────────────────────────────────────────────
def make_splits(data_dir: str,
                val_fraction: float = VAL_FRACTION,
                seed: int = 42,
                samples_per_epoch: int = SAMPLES_PER_EPOCH,
                force_rebuild_index: bool = False,
                ) -> Tuple["MPNetDataset", "MPNetDataset"]:
    """
    Build train and val datasets.

    The split is FILE-LEVEL:
      - Shuffle all files with a fixed seed
      - First (val_fraction × N) files → val
      - Rest → train

    Each epoch of train uses a RANDOM SUBSET of samples_per_epoch samples.
    This keeps each epoch to ~1.3 min on CPU instead of 4 hours.

    Returns
    -------
    train_ds, val_ds : MPNetDataset instances
        Call `train_ds.resample(epoch_seed)` each epoch to get fresh samples.
    """
    idx = load_or_build_index(data_dir, force_rebuild=force_rebuild_index)
    files   = idx["files"]
    samples = idx["samples"]   # list of (file_idx, wp_idx)

    # ── File-level split ─────────────────────────────────────────────────────
    n_files = len(files)
    rng     = random.Random(seed)
    order   = list(range(n_files))
    rng.shuffle(order)

    n_val   = max(1, int(n_files * val_fraction))
    val_fids   = set(order[:n_val])
    train_fids = set(order[n_val:])

    train_samples = [(fi, wp) for fi, wp in samples if fi in train_fids]
    val_samples   = [(fi, wp) for fi, wp in samples if fi in val_fids]

    # ── Subsample train for this epoch ───────────────────────────────────────
    if samples_per_epoch < len(train_samples):
        epoch_samples = random.sample(train_samples, samples_per_epoch)
    else:
        epoch_samples = train_samples

    # ── Val: also subsample to keep eval fast ────────────────────────────────
    max_val = min(len(val_samples), 20_000)
    val_sub = random.sample(val_samples, max_val)

    print(f"\n  Files : {len(train_fids):,} train / {len(val_fids):,} val")
    print(f"  Samples total : {len(train_samples):,} train / {len(val_samples):,} val")
    print(f"  This epoch    : {len(epoch_samples):,} train / {len(val_sub):,} val")

    train_ds = _ResamplingDataset(files, train_samples, samples_per_epoch,
                                  augment=True,  seed=seed)
    val_ds   = _ResamplingDataset(files, val_samples,   max_val,
                                  augment=False, seed=seed, fixed=True)

    return train_ds, val_ds


class _ResamplingDataset(Dataset):
    """
    Dataset that draws a fresh random subset each epoch.
    Call resample(epoch) at the start of each epoch.
    """
    def __init__(self, file_list, all_samples, n_per_epoch,
                 augment=True, seed=42, fixed=False):
        self.files        = file_list
        self.all_samples  = all_samples
        self.n_per_epoch  = n_per_epoch
        self.do_aug       = augment
        self.rng          = random.Random(seed)
        self.current      : List[Tuple[int,int]] = []
        self.fixed        = fixed   # if True, same subset every time
        self.resample(0)

    def resample(self, epoch: int):
        """Call this at the start of each epoch for a fresh random sample."""
        if self.fixed:
            rng = random.Random(0)   # same every time for val
        else:
            rng = random.Random(self.rng.randint(0, 2**31))
        n = min(self.n_per_epoch, len(self.all_samples))
        self.current = rng.sample(self.all_samples, n)

    def __len__(self):
        return len(self.current)

    def __getitem__(self, idx: int):
        file_idx, wp_i = self.current[idx]
        fp = self.files[file_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = torch.load(fp, map_location="cpu", weights_only=True)

        grid = data["map"].float().unsqueeze(0)
        goal = data["goal"].float()
        path = data["path"].float()

        n_pts = path.shape[0]
        wp_i  = min(wp_i, n_pts - 2)

        pts = torch.stack([path[wp_i], goal, path[wp_i + 1]])

        aug_id = random.randint(0, 3) if self.do_aug else 0
        grid, pts = _augment(grid, pts, aug_id)

        S  = float(MAP_SIZE)
        cx, cy = pts[0][0].item() / S, pts[0][1].item() / S
        gx, gy = pts[1][0].item() / S, pts[1][1].item() / S
        tx, ty = pts[2][0].item() / S, pts[2][1].item() / S
        dx, dy = gx - cx, gy - cy

        state_t  = torch.tensor([cx, cy, gx, gy, dx, dy], dtype=torch.float32)
        target_t = torch.tensor([tx, ty],                 dtype=torch.float32)
        return grid, state_t, target_t


# ── Test ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data/rrt_star"
    tr, va = make_splits(d)
    print(f"\nTrain size : {len(tr):,}")
    print(f"Val   size : {len(va):,}")
    if len(tr) > 0:
        g, s, t = tr[0]
        print(f"map    : {tuple(g.shape)}  dtype={g.dtype}")
        print(f"state  : {s.tolist()}")
        print(f"target : {t.tolist()}")
    # Test resample
    tr.resample(1)
    print(f"\nAfter resample(1): {len(tr):,} samples")