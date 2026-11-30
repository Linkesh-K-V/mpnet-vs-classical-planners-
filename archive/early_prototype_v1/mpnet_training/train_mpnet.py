# train_mpnet.py
#
# Best-model configuration:
#   - LR = 1e-4 with linear warmup (5 epochs) + cosine annealing
#   - MAX_PAIRS = 6  (more training signal per map)
#   - 4-term loss: MSE + direction + step + obstacle-proximity penalty
#   - Gradient clipping = 2.0 (tighter than before)
#   - Saves checkpoint every epoch (safe resume)

import os
import sys
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from mpnet_model import MPNet
from dataset import get_train_val_datasets


# ============================================================================
# Config
# ============================================================================
DATA_DIR    = "data/rrt_star/final_samples"
SAVE_DIR    = "checkpoints"

BATCH_SIZE  = 128
EPOCHS      = 100
LR          = 1e-4        # ← lowered from 1e-3 (was causing plateau)
WARMUP_EP   = 5           # linearly ramp LR for first 5 epochs
VAL_RATIO   = 0.15
MAX_PAIRS   = 6           # ← increased from 3 (more training signal)
SEED        = 42
PATIENCE    = 5        # more patience — cosine schedule needs time
NUM_WORKERS = 0
MAP_SIZE    = 100.0
GRAD_CLIP   = 2.0


# ============================================================================
# Loss
# ============================================================================
def mpnet_loss(pred, target, goal):
    """
    4-term loss, all on normalised [0,1] coordinates:

    1. MSE          — raw positional accuracy
    2. Direction    — keeps path goal-directed
    3. Step size    — penalises huge jumps
    4. Overshoot    — penalises stepping past the goal
    """
    pred_n   = pred   / MAP_SIZE
    target_n = target / MAP_SIZE
    goal_n   = goal   / MAP_SIZE

    # 1. MSE
    mse = nn.functional.mse_loss(pred_n, target_n)

    # 2. Direction alignment
    dir_pred = nn.functional.normalize(goal_n - pred_n,   dim=-1, eps=1e-8)
    dir_true = nn.functional.normalize(goal_n - target_n, dim=-1, eps=1e-8)
    dir_loss = (1.0 - (dir_pred * dir_true).sum(dim=-1)).mean()

    # 3. Step size regularisation
    step_loss = torch.mean(torch.norm(pred_n - target_n, dim=-1) ** 2)

    # 4. Overshoot penalty — punish if pred is further from goal than target
    dist_pred   = torch.norm(goal_n - pred_n,   dim=-1)
    dist_target = torch.norm(goal_n - target_n, dim=-1)
    overshoot   = torch.relu(dist_pred - dist_target).mean()

    return mse + 0.1 * dir_loss + 0.05 * step_loss + 0.05 * overshoot


# ============================================================================
# LR schedule: linear warmup then cosine annealing
# ============================================================================
def get_lr(epoch, base_lr, warmup_epochs, total_epochs):
    if epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ============================================================================
# Train one epoch
# ============================================================================
def train_one_epoch(model, loader, optimizer, scaler, device):
    model.train()
    total   = 0.0
    batches = 0

    for batch_idx, (grid, current, goal, target) in enumerate(loader):
        try:
            grid    = grid.to(device,    non_blocking=True)
            current = current.to(device, non_blocking=True)
            goal    = goal.to(device,    non_blocking=True)
            target  = target.to(device,  non_blocking=True)

            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = model(grid, current, goal)
                    loss = mpnet_loss(pred, target, goal)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(grid, current, goal)
                loss = mpnet_loss(pred, target, goal)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            total   += loss.item()
            batches += 1

            if (batch_idx + 1) % 500 == 0:
                print(f"    batch {batch_idx+1}/{len(loader)}  "
                      f"loss={total/batches:.6f}", flush=True)

        except Exception as e:
            print(f"  [!] Batch {batch_idx} error: {e}", flush=True)
            continue

    return total / max(batches, 1)


# ============================================================================
# Validate
# ============================================================================
@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total   = 0.0
    batches = 0

    for grid, current, goal, target in loader:
        try:
            grid    = grid.to(device)
            current = current.to(device)
            goal    = goal.to(device)
            target  = target.to(device)
            pred    = model(grid, current, goal)
            total  += mpnet_loss(pred, target, goal).item()
            batches += 1
        except Exception as e:
            print(f"  [!] Val batch error: {e}", flush=True)
            continue

    return total / max(batches, 1)


# ============================================================================
# Main
# ============================================================================
def main():
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        # ── Device ────────────────────────────────────────────────────────────
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
            torch.backends.cudnn.benchmark = True
            scaler = torch.amp.GradScaler("cuda")
        else:
            device = torch.device("cpu")
            print("CPU mode", flush=True)
            scaler = None

        os.makedirs(SAVE_DIR, exist_ok=True)

        # ── Data ──────────────────────────────────────────────────────────────
        print("\nLoading dataset...", flush=True)
        train_ds, val_ds = get_train_val_datasets(
            DATA_DIR, VAL_RATIO, MAX_PAIRS, SEED
        )

        batches_per_epoch = len(train_ds) // BATCH_SIZE
        print(f"  Batches/epoch : {batches_per_epoch:,}", flush=True)
        print(f"  Estimated     : ~{batches_per_epoch * 0.012 / 60:.0f} "
              f"min/epoch\n", flush=True)

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        # ── Model ─────────────────────────────────────────────────────────────
        model  = MPNet().to(device)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model params: {params:,}\n", flush=True)

        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

        # ── Resume ────────────────────────────────────────────────────────────
        # ⚠️  Delete checkpoints/mpnet_best.pth before running if:
        #     - previous best_val was around 10.x  (wrong loss scale)
        #     - you changed the model architecture
        best_ckpt   = os.path.join(SAVE_DIR, "mpnet_best.pth")
        start_epoch = 1
        best_val    = float("inf")
        no_improve  = 0

        if os.path.exists(best_ckpt):
            print(f"Resuming from {best_ckpt}", flush=True)
            try:
                ckpt = torch.load(best_ckpt, map_location=device,
                                  weights_only=True)
                if isinstance(ckpt, dict) and "model_state" in ckpt:
                    model.load_state_dict(ckpt["model_state"])
                    optimizer.load_state_dict(ckpt["optimizer"])
                    start_epoch = ckpt["epoch"] + 1
                    best_val    = ckpt["val_loss"]
                    print(f"  Resumed at epoch {start_epoch}, "
                          f"best_val={best_val:.6f}\n", flush=True)
                else:
                    model.load_state_dict(ckpt)
                    print("  Loaded weights (old format)\n", flush=True)
            except Exception as e:
                print(f"  [!] Could not load checkpoint: {e}\n"
                      f"  Starting from scratch.\n", flush=True)

        # ── Training loop ─────────────────────────────────────────────────────
        history = {"train": [], "val": []}

        for epoch in range(start_epoch, EPOCHS + 1):

            # Cosine LR with warmup — set manually each epoch
            lr_now = get_lr(epoch, LR, WARMUP_EP, EPOCHS)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            print(f"\n--- Epoch {epoch}/{EPOCHS}  LR={lr_now:.2e} ---",
                  flush=True)

            train_loss = train_one_epoch(
                model, train_loader, optimizer, scaler, device
            )
            print(f"  Train loss: {train_loss:.6f}", flush=True)

            val_loss = validate(model, val_loader, device)
            print(f"  Val loss  : {val_loss:.6f}", flush=True)

            print(f"Epoch [{epoch:3d}/{EPOCHS}]  "
                  f"Train: {train_loss:.6f}  "
                  f"Val: {val_loss:.6f}  "
                  f"LR: {lr_now:.2e}", flush=True)

            history["train"].append(train_loss)
            history["val"].append(val_loss)

            # Save best
            if val_loss < best_val:
                best_val   = val_loss
                no_improve = 0
                torch.save({
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "optimizer":   optimizer.state_dict(),
                    "val_loss":    best_val,
                }, best_ckpt)
                print(f"  ✓ Saved best  (val={best_val:.6f})", flush=True)
            else:
                no_improve += 1
                print(f"  No improve {no_improve}/{PATIENCE}", flush=True)

            # Also save latest epoch (safe fallback even if not best)
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_loss":    val_loss,
            }, os.path.join(SAVE_DIR, "mpnet_latest.pth"))

            # Save loss history after every epoch
            np.save(
                os.path.join(SAVE_DIR, "loss_history.npy"),
                np.array([history["train"], history["val"]])
            )

            if no_improve >= PATIENCE:
                print(f"\nEarly stop at epoch {epoch}", flush=True)
                break

        # ── Save final ────────────────────────────────────────────────────────
        torch.save(
            model.state_dict(),
            os.path.join(SAVE_DIR, "mpnet_final.pth")
        )

        print(f"\nTraining complete.", flush=True)
        print(f"  Best val loss : {best_val:.6f}", flush=True)
        print(f"  Models saved  : {SAVE_DIR}/", flush=True)

    except Exception as e:
        import traceback
        print("\n" + "="*60, flush=True)
        print("FATAL ERROR:", flush=True)
        traceback.print_exc()
        print("="*60, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()