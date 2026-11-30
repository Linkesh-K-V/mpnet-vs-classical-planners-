# train_mpnet.py
#
# MPNet training — clean rewrite with all known issues fixed.
#
# ══════════════════════════════════════════════════════════════════════════════
# WHAT WAS WRONG BEFORE (and what's fixed now)
# ══════════════════════════════════════════════════════════════════════════════
#
#  1. TypeError: verbose= removed in PyTorch 2.4+
#     FIX: Removed verbose from ReduceLROnPlateau. Use print() manually.
#
#  2. Two conflicting LR schedulers (LambdaLR + ReduceLROnPlateau)
#     They fight each other — cosine reduces LR, plateau tries to hold it.
#     FIX: Single OneCycleLR scheduler. Warmup + cosine in one, no conflicts.
#
#  7. [NEW BUG FIXED] scheduler.step() was never called inside run_epoch()
#     OneCycleLR must step EVERY BATCH. Without this, LR stayed frozen at
#     1e-5 for all 60 epochs — model never saw the peak LR of 1e-4.
#     FIX: scheduler passed into run_epoch(), stepped after every optimizer.step()
#
#  3. 19M samples/epoch = 252 minutes on CPU → completely unusable
#     FIX: SAMPLES_PER_EPOCH=100_000 cap. ~1.3 min/epoch on your CPU.
#          Dataset resamples randomly every epoch → sees different data.
#
#  4. Index rebuild on every run (scanning 584k files = slow startup)
#     FIX: Persistent .mpnet_index.pkl. Build once (~2 min), reload in <0.5s.
#
#  5. Single loss (Huber only) — model can guess position without learning
#     direction or progress toward goal
#     FIX: Composite loss: Huber + DirectionLoss + ProgressPenalty
#          See mpnet_model.py MPNetLoss for details.
#
#  6. No meaningful metrics — just "loss=0.005" with no units
#     FIX: Track avg_error_px (Huber × MAP_SIZE), pct_within_10px, pct_within_5px
#
# ══════════════════════════════════════════════════════════════════════════════
# QUICK START
# ══════════════════════════════════════════════════════════════════════════════
#   # Fresh training:
#   python train_mpnet.py
#
#   # Resume from last checkpoint:
#   python train_mpnet.py --resume
#
#   # Resume from specific checkpoint:
#   python train_mpnet.py --resume --checkpoint checkpoints/mpnet_best.pth
#
#   # Rebuild dataset index (if you added new .pt files):
#   python train_mpnet.py --rebuild-index
#
# ══════════════════════════════════════════════════════════════════════════════
# ESTIMATED TIMES  (i7-12650H, no GPU)
# ══════════════════════════════════════════════════════════════════════════════
#   Startup (first run)  : ~2 min  (building .mpnet_index.pkl once)
#   Startup (next runs)  : ~5 sec  (loading cached index)
#   Per epoch            : ~3-5 min  (100k samples, batch=64)
#   60 epochs total      : ~3-5 hours
#   Convergence expected : epoch 20-35 (val ≈ 0.004-0.006, err ≈ 5-7px)
#
# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT FILES
# ══════════════════════════════════════════════════════════════════════════════
#   checkpoints/mpnet_best.pth    ← saved whenever val_loss improves
#   checkpoints/mpnet_latest.pth  ← saved every epoch (safe to interrupt)
#   checkpoints/mpnet_epoch_N.pth ← periodic backup every SAVE_EVERY epochs

import os
import sys
import time
import math
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mpnet_model import MPNet, MPNetLoss, MAP_SIZE
from dataset import make_splits, SAMPLES_PER_EPOCH


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG  (change here or via CLI args)
# ══════════════════════════════════════════════════════════════════════════════
DATA_DIR          = "data/rrt_star"
CKPT_DIR          = "checkpoints"
SEED              = 42

EPOCHS            = 60
BATCH_SIZE        = 64
LR_MAX            = 1e-4         # peak LR for OneCycleLR
LR_START_FACTOR   = 0.1          # initial LR = LR_MAX × factor (warmup)
WEIGHT_DECAY      = 1e-4
DROPOUT           = 0.10

SAMPLES_PER_EPOCH_CFG = SAMPLES_PER_EPOCH   # 100_000
NUM_WORKERS       = 0            # 0 required on Windows (Error 1455 with >0)
VAL_FRACTION      = 0.15
GRADIENT_CLIP     = 1.0
SAVE_EVERY        = 5            # save epoch checkpoint every N epochs
PATIENCE_STOP     = 20           # early stopping: no improvement for N epochs
AMP               = True         # mixed precision — auto-disabled on CPU


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: str, model, optimizer, scheduler,
                    epoch: int, val_loss: float, best_val: float,
                    metrics: dict = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch":     epoch,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "val_loss":  val_loss,
        "best_val":  best_val,
        "metrics":   metrics or {},
    }, path)


def load_checkpoint(path: str, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
    except Exception:
        pass   # ignore if scheduler shape changed (e.g. epochs changed)
    epoch    = ckpt["epoch"]
    val_loss = ckpt["val_loss"]
    best_val = ckpt.get("best_val", val_loss)
    metrics  = ckpt.get("metrics", {})
    return epoch, val_loss, best_val, metrics


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """
    preds, targets: (B, 2) normalized [0,1].
    Returns dict with pixel-space error statistics.
    """
    err_px    = (preds - targets).norm(dim=1) * MAP_SIZE   # L2 error per sample
    avg_err   = err_px.mean().item()
    pct_10    = (err_px < 10.0).float().mean().item() * 100
    pct_5     = (err_px < 5.0).float().mean().item()  * 100
    return {
        "avg_err_px": avg_err,
        "pct_10px":   pct_10,
        "pct_5px":    pct_5,
    }


# ══════════════════════════════════════════════════════════════════════════════
# TRAIN / VAL ONE EPOCH
# ══════════════════════════════════════════════════════════════════════════════
def run_epoch(model, loader, optimizer, scaler, loss_fn, device,
              is_train: bool, scheduler=None) -> tuple:
    """
    Run one epoch of training or validation.
    scheduler must be passed when is_train=True with OneCycleLR —
    it must be stepped EVERY BATCH (not every epoch).
    Previously scheduler.step() was never called → LR stuck at 1e-5.
    """
    model.train(is_train)
    total_loss = 0.0
    all_preds, all_targets = [], []
    n = 0

    with torch.set_grad_enabled(is_train):
        for maps, states, targets in loader:
            maps    = maps.to(device,    non_blocking=True)
            states  = states.to(device,  non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            # Forward (with AMP if enabled)
            with torch.amp.autocast(device_type=device.type,
                                    enabled=(scaler is not None)):
                preds              = model(maps, states)
                loss, _loss_parts  = loss_fn(preds, targets, states)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                    optimizer.step()

                # ── OneCycleLR must step EVERY BATCH, not every epoch ────────
                if scheduler is not None:
                    scheduler.step()

            B = maps.size(0)
            total_loss += loss.item() * B
            n += B

            # Collect for metrics (detach from graph)
            all_preds.append(preds.detach().cpu())
            all_targets.append(targets.detach().cpu())

    avg_loss  = total_loss / max(n, 1)
    all_p     = torch.cat(all_preds,   dim=0)
    all_t     = torch.cat(all_targets, dim=0)
    metrics   = compute_metrics(all_p, all_t)

    return avg_loss, metrics


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Train MPNet")
    parser.add_argument("--data-dir",       default=DATA_DIR)
    parser.add_argument("--ckpt-dir",       default=CKPT_DIR)
    parser.add_argument("--resume",         action="store_true",
                        help="Resume from mpnet_latest.pth")
    parser.add_argument("--checkpoint",     default=None,
                        help="Path to specific .pth file to resume from")
    parser.add_argument("--epochs",         type=int,   default=EPOCHS)
    parser.add_argument("--batch-size",     type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",             type=float, default=LR_MAX)
    parser.add_argument("--seed",           type=int,   default=SEED)
    parser.add_argument("--samples",        type=int,
                        default=SAMPLES_PER_EPOCH_CFG,
                        help="Training samples per epoch (default 100k)")
    parser.add_argument("--no-amp",         action="store_true",
                        help="Disable mixed precision")
    parser.add_argument("--rebuild-index",  action="store_true",
                        help="Force rebuild the .mpnet_index.pkl file")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ── Device ────────────────────────────────────────────────────────────────
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = AMP and not args.no_amp and device.type == "cuda"
    scaler  = torch.amp.GradScaler() if use_amp else None

    print(f"\n{'='*62}")
    print(f"  MPNet Training")
    print(f"{'='*62}")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"  Device       : {device}  ({gpu_name})")
    print(f"  AMP          : {use_amp}")
    print(f"  Seed         : {args.seed}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Peak LR      : {args.lr}")
    print(f"  Max epochs   : {args.epochs}")
    print(f"  Samples/epoch: {args.samples:,}  (~{args.samples//args.batch_size} batches)")
    est_min = args.samples // args.batch_size * 50 / 1000 / 60
    print(f"  Est. time/ep : ~{est_min:.0f} min (CPU) / ~{est_min/10:.0f} min (GPU)")

    # ── Dataset ───────────────────────────────────────────────────────────────
    print(f"\nPreparing dataset ...")
    train_ds, val_ds = make_splits(
        args.data_dir,
        val_fraction=VAL_FRACTION,
        seed=args.seed,
        samples_per_epoch=args.samples,
        force_rebuild_index=args.rebuild_index,
    )

    # DataLoader — NUM_WORKERS=0 on Windows to avoid shared memory error
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model   = MPNet(dropout=DROPOUT).to(device)
    loss_fn = MPNetLoss(w_pos=0.6, w_dir=0.3, w_prog=0.1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model params : {n_params:,}")

    # ── Optimizer + Scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr / 10,           # OneCycleLR starts at pct_start × max_lr
        weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = len(train_loader)
    # OneCycleLR: warmup for pct_start fraction, then cosine down
    # pct_start=0.1 → warmup for 10% of total steps
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr         = args.lr,
        epochs         = args.epochs,
        steps_per_epoch= steps_per_epoch,
        pct_start      = 0.1,             # 10% warmup
        div_factor     = 10.0,            # initial_lr = max_lr / 10
        final_div_factor = 1e4,           # final_lr  = initial_lr / 1e4
        anneal_strategy= "cos",
    )

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 0
    best_val    = float("inf")
    no_improve  = 0

    resume_path = args.checkpoint
    if resume_path is None and args.resume:
        resume_path = os.path.join(args.ckpt_dir, "mpnet_latest.pth")

    if resume_path and os.path.exists(resume_path):
        start_epoch, last_val, best_val, last_metrics = load_checkpoint(
            resume_path, model, optimizer, scheduler, device)
        start_epoch += 1
        print(f"\n  Resumed from  : {resume_path}")
        print(f"  Last epoch    : {start_epoch - 1}")
        print(f"  Best val loss : {best_val:.6f}  "
              f"({best_val * MAP_SIZE:.2f}px avg error)")
    elif resume_path:
        print(f"\n  [!] Checkpoint not found: {resume_path} — starting fresh")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_path   = os.path.join(args.ckpt_dir, "mpnet_best.pth")
    latest_path = os.path.join(args.ckpt_dir, "mpnet_latest.pth")

    # Header
    print(f"\n{'='*90}")
    print(f"  {'Ep':>3}  {'TrLoss':>8}  {'VaLoss':>8}  "
          f"{'ErrPx':>7}  {'<10px%':>7}  {'<5px%':>6}  "
          f"{'LR':>9}  {'Time':>6}")
    print(f"{'─'*90}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # Fresh random subset of training data this epoch
        train_ds.resample(epoch)

        # Train — scheduler steps every batch (OneCycleLR requirement)
        tr_loss, tr_m = run_epoch(
            model, train_loader, optimizer, scaler,
            loss_fn, device, is_train=True, scheduler=scheduler)

        # Val — no scheduler stepping during eval
        va_loss, va_m = run_epoch(
            model, val_loader, optimizer, scaler,
            loss_fn, device, is_train=False, scheduler=None)

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed    = time.time() - t0
        is_best    = va_loss < best_val

        if is_best:
            best_val   = va_loss
            no_improve = 0
            save_checkpoint(best_path, model, optimizer, scheduler,
                            epoch, va_loss, best_val, va_m)
            marker = " ★"
        else:
            no_improve += 1
            marker = ""

        save_checkpoint(latest_path, model, optimizer, scheduler,
                        epoch, va_loss, best_val, va_m)

        if (epoch + 1) % SAVE_EVERY == 0:
            ep_path = os.path.join(args.ckpt_dir, f"mpnet_epoch_{epoch+1}.pth")
            save_checkpoint(ep_path, model, optimizer, scheduler,
                            epoch, va_loss, best_val, va_m)

        print(f"  {epoch+1:>3}  {tr_loss:>8.5f}  {va_loss:>8.5f}  "
              f"{va_m['avg_err_px']:>7.2f}  "
              f"{va_m['pct_10px']:>7.1f}  "
              f"{va_m['pct_5px']:>6.1f}  "
              f"{current_lr:>9.2e}  "
              f"{elapsed:>5.0f}s"
              + marker, flush=True)

        # Early stopping
        if no_improve >= PATIENCE_STOP:
            print(f"\n  Early stopping after {PATIENCE_STOP} epochs without "
                  f"improvement.\n  Best val loss: {best_val:.6f} "
                  f"({best_val * MAP_SIZE:.2f}px)")
            break

    # ── Done ──────────────────────────────────────────────────────────────────
    print(f"{'='*90}")
    print(f"\n  Training complete.")
    print(f"  Best val loss  : {best_val:.6f}  ({best_val*MAP_SIZE:.2f}px avg error)")
    print(f"  Best checkpoint: {best_path}")
    print(f"\n  METRICS GUIDE:")
    print(f"    ErrPx    = average L2 error in pixels  (lower = better)")
    print(f"    <10px%   = % of predictions within 10px (higher = better)")
    print(f"    <5px%    = % of predictions within  5px (higher = better)")
    print(f"    Target   : ErrPx < 7px,  <10px% > 85%,  <5px% > 60%")
    print()


if __name__ == "__main__":
    main()