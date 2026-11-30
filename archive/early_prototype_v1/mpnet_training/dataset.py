# dataset.py

import os
import random
import torch
from torch.utils.data import Dataset


class MPNetDatasetSplit(Dataset):

    def __init__(self, data_dir, allowed_files,
                 max_pairs=6, augment=False):
        self.data_dir = data_dir
        self.augment  = augment
        self.index    = []

        for fname in sorted(allowed_files):
            fpath = os.path.join(data_dir, fname)
            try:
                data = torch.load(fpath, weights_only=True)
                n    = data["path"].shape[0]
                if n < 2:
                    continue
                for i in range(min(n - 1, max_pairs)):
                    self.index.append((fpath, i))
            except Exception as e:
                print(f"  [!] Skipping {fpath}: {e}", flush=True)

        split = "train" if augment else "val"
        print(f"  [{split}] {len(allowed_files):,} files → "
              f"{len(self.index):,} pairs  (max {max_pairs}/file)", flush=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fpath, step = self.index[idx]

        try:
            data = torch.load(fpath, weights_only=True)
        except Exception:
            dummy = torch.zeros(2)
            return torch.zeros(1, 100, 100), dummy, dummy, dummy

        grid    = data["map"].float().unsqueeze(0)
        path    = data["path"].float()
        goal    = data["goal"].float()
        current = path[step]
        target  = path[step + 1]

        if self.augment:
            grid, current, goal, target = _augment(
                grid, current, goal, target
            )

        return grid, current, goal, target


def _augment(grid, current, goal, target):
    H = float(grid.shape[1])
    W = float(grid.shape[2])

    if random.random() < 0.5:
        grid    = torch.flip(grid, dims=[2])
        current = current.clone(); current[0] = W - 1 - current[0]
        goal    = goal.clone();    goal[0]    = W - 1 - goal[0]
        target  = target.clone();  target[0]  = W - 1 - target[0]

    if random.random() < 0.5:
        grid    = torch.flip(grid, dims=[1])
        current = current.clone(); current[1] = H - 1 - current[1]
        goal    = goal.clone();    goal[1]    = H - 1 - goal[1]
        target  = target.clone();  target[1]  = H - 1 - target[1]

    if random.random() < 0.3:
        # 90-degree rotation
        grid    = torch.rot90(grid, k=1, dims=[1, 2])
        current = current.clone()
        goal    = goal.clone()
        target  = target.clone()
        cx, cy  = current[0].item(), current[1].item()
        gx, gy  = goal[0].item(),    goal[1].item()
        tx, ty  = target[0].item(),  target[1].item()
        current[0] = cy;        current[1] = W - 1 - cx
        goal[0]    = gy;        goal[1]    = W - 1 - gx
        target[0]  = ty;        target[1]  = W - 1 - tx

    return grid, current, goal, target


def get_train_val_datasets(data_dir, val_ratio=0.15,
                           max_pairs=6, seed=42):
    files = sorted([f for f in os.listdir(data_dir) if f.endswith(".pt")])

    if not files:
        raise RuntimeError(f"No .pt files found in {data_dir}")

    rng = random.Random(seed)
    rng.shuffle(files)

    n_val     = max(1, int(len(files) * val_ratio))
    val_files = set(files[:n_val])
    trn_files = set(files[n_val:])

    print(f"  Split: {len(trn_files):,} train files, "
          f"{len(val_files):,} val files", flush=True)

    train_ds = MPNetDatasetSplit(data_dir, trn_files,
                                 max_pairs=max_pairs, augment=True)
    val_ds   = MPNetDatasetSplit(data_dir, val_files,
                                 max_pairs=max_pairs, augment=False)

    return train_ds, val_ds