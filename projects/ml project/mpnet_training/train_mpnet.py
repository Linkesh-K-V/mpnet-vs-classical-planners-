# train_mpnet.py
#
# MPNet training — with training curve saving and plotting.
#
# NEW in this version:
#   - Saves loss history to checkpoints/training_history.csv  every epoch
#   - Saves training curve plot to checkpoints/training_curves.png every epoch
#   - If you resume, history is loaded from CSV and curves continue from where
#     they left off — no data lost on interruption
#   - Plot shows: Train Loss, Val Loss, both overlaid, Avg Error (px),
#                 % within 10px and 5px, and a best-checkpoint summary table
#
# ══════════════════════════════════════════════════════════════════════════════
# QUICK START
# ══════════════════════════════════════════════════════════════════════════════
#   python train_mpnet.py               # fresh training
#   python train_mpnet.py --resume      # resume and continue curves

import os, sys, time, math, argparse, random, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mpnet_model import MPNet, MPNetLoss, MAP_SIZE
from dataset import make_splits, SAMPLES_PER_EPOCH


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
DATA_DIR              = "data/rrt_star"
CKPT_DIR              = "checkpoints"
SEED                  = 42
EPOCHS                = 60
BATCH_SIZE            = 64
LR_MAX                = 1e-4
WEIGHT_DECAY          = 1e-4
DROPOUT               = 0.10
SAMPLES_PER_EPOCH_CFG = SAMPLES_PER_EPOCH
NUM_WORKERS           = 0
VAL_FRACTION          = 0.15
GRADIENT_CLIP         = 1.0
SAVE_EVERY            = 5
PATIENCE_STOP         = 20
AMP                   = True

BG='#1a1a2e'; PANEL='#16213e'; GRID_C='#0f3460'; TEXT='#e0e0e0'


# ══════════════════════════════════════════════════════════════════════════════
# HISTORY — CSV so curves survive interruption / resume
# ══════════════════════════════════════════════════════════════════════════════
COLS = ['epoch','train_loss','val_loss','avg_err_px','pct_10px','pct_5px','lr','time_s']

def load_history(path):
    if not os.path.exists(path): return []
    with open(path,'r',newline='') as f:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]

def save_row(path, row):
    exists = os.path.exists(path)
    with open(path,'a',newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if not exists: w.writeheader()
        w.writerow({k: row.get(k,'') for k in COLS})


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ══════════════════════════════════════════════════════════════════════════════
def plot_curves(history, out_path):
    if len(history) < 2: return

    ep   = [r['epoch']      for r in history]
    tr   = [r['train_loss'] for r in history]
    va   = [r['val_loss']   for r in history]
    err  = [r['avg_err_px'] for r in history]
    p10  = [r['pct_10px']   for r in history]
    p5   = [r['pct_5px']    for r in history]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), facecolor=BG)
    fig.suptitle('MPNet V3 — Training Curves', color=TEXT,
                 fontsize=14, fontweight='bold', y=0.99)

    def _ax(ax, title, ylabel):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=8)
        for sp in ax.spines.values(): sp.set_color(GRID_C)
        ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
        ax.set_title(title, color=TEXT, fontsize=9, fontweight='bold', pad=5)
        ax.set_xlabel('Epoch', color=TEXT, fontsize=8)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=8)
        ax.grid(True, color=GRID_C, lw=0.4, alpha=0.6)

    # Panel 1 — Train Loss
    ax = axes[0][0]; _ax(ax, 'Training Loss', 'Loss')
    ax.plot(ep, tr, color='#FF9800', lw=1.8, label='Train Loss')
    ax.axvline(ep[int(np.argmin(tr))], color='#FF9800', lw=0.8,
               linestyle='--', alpha=0.5)
    ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Panel 2 — Val Loss
    ax = axes[0][1]; _ax(ax, 'Validation Loss', 'Loss')
    bi  = int(np.argmin(va)); bv = va[bi]
    ax.plot(ep, va, color='#2196F3', lw=1.8, label='Val Loss')
    ax.axvline(ep[bi], color='gold', lw=1.0, linestyle='--', alpha=0.8,
               label=f'Best {bv:.5f} @ ep {int(ep[bi])}')
    ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Panel 3 — Both overlaid
    ax = axes[0][2]; _ax(ax, 'Train vs Val Loss', 'Loss')
    ax.plot(ep, tr, color='#FF9800', lw=1.5, label='Train')
    ax.plot(ep, va, color='#2196F3', lw=1.5, label='Val')
    ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Panel 4 — Avg Error px
    ax = axes[1][0]; _ax(ax, 'Avg Waypoint Error', 'Error (px)')
    ax.plot(ep, err, color='#E91E63', lw=1.8, label='Avg Error (px)')
    ax.axhline(7.0, color='white', lw=0.8, linestyle='--', alpha=0.5,
               label='Target < 7px')
    ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Panel 5 — % accuracy
    ax = axes[1][1]; _ax(ax, 'Prediction Accuracy', '% of Predictions')
    ax.plot(ep, p10, color='#4CAF50', lw=1.8, label='Within 10px')
    ax.plot(ep, p5,  color='#9C27B0', lw=1.8, label='Within 5px')
    ax.axhline(85.0, color='#4CAF50', lw=0.7, linestyle='--', alpha=0.5,
               label='Target >85%')
    ax.axhline(60.0, color='#9C27B0', lw=0.7, linestyle='--', alpha=0.5,
               label='Target >60%')
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Panel 6 — Summary table
    ax = axes[1][2]; ax.set_facecolor(PANEL); ax.axis('off')
    br = history[bi]
    tdata = [
        ['Total epochs',    str(len(history))],
        ['Best val loss',   f"{br['val_loss']:.5f}"],
        ['Best epoch',      str(int(br['epoch']))],
        ['Avg error (px)',  f"{br['avg_err_px']:.2f}px"],
        ['Within 10px',     f"{br['pct_10px']:.1f}%"],
        ['Within 5px',      f"{br['pct_5px']:.1f}%"],
        ['Target ErrPx<7',  'PASS' if br['avg_err_px']<7.0 else 'FAIL'],
        ['Target >85% 10px','PASS' if br['pct_10px']>85.0  else 'FAIL'],
        ['Target >60% 5px', 'PASS' if br['pct_5px']>60.0   else 'FAIL'],
    ]
    tbl = ax.table(cellText=tdata, colLabels=['Metric','Value'],
                   cellLoc='center', loc='center', bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c),cell in tbl.get_celld().items():
        bg = '#0d1b2a' if r==0 else PANEL
        fg = 'gold'    if r==0 else TEXT
        # highlight PASS/FAIL
        if r>0 and c==1:
            v = tdata[r-1][1]
            if v=='PASS': fg='#4CAF50'
            elif v=='FAIL': fg='#E91E63'
        cell.set_facecolor(bg); cell.set_text_props(color=fg)
        cell.set_edgecolor(GRID_C)
    ax.set_title('Best Checkpoint Summary', color=TEXT,
                 fontsize=9, fontweight='bold', pad=5)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def save_ckpt(path, model, opt, sch, epoch, val_loss, best_val, metrics=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'epoch':epoch,'model':model.state_dict(),
                'optimizer':opt.state_dict(),'scheduler':sch.state_dict(),
                'val_loss':val_loss,'best_val':best_val,
                'metrics':metrics or {}}, path)

def load_ckpt(path, model, opt, sch, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model'])
    try: opt.load_state_dict(ck['optimizer']); sch.load_state_dict(ck['scheduler'])
    except: pass
    return ck['epoch'], ck['val_loss'], ck.get('best_val',ck['val_loss']), ck.get('metrics',{})

def metrics_fn(preds, targets):
    err = (preds-targets).norm(dim=1)*MAP_SIZE
    return {'avg_err_px':err.mean().item(),
            'pct_10px':(err<10).float().mean().item()*100,
            'pct_5px': (err<5).float().mean().item()*100}

def run_epoch(model, loader, opt, scaler, loss_fn, device, is_train, sch=None):
    model.train(is_train)
    total=0.; preds_all=[]; tgts_all=[]; n=0
    with torch.set_grad_enabled(is_train):
        for maps,states,targets in loader:
            maps=maps.to(device,non_blocking=True)
            states=states.to(device,non_blocking=True)
            targets=targets.to(device,non_blocking=True)
            if is_train: opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,enabled=scaler is not None):
                preds=model(maps,states); loss,_=loss_fn(preds,targets,states)
            if is_train:
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(),GRADIENT_CLIP)
                    scaler.step(opt); scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),GRADIENT_CLIP)
                    opt.step()
                if sch: sch.step()
            B=maps.size(0); total+=loss.item()*B; n+=B
            preds_all.append(preds.detach().cpu())
            tgts_all.append(targets.detach().cpu())
    return total/max(n,1), metrics_fn(torch.cat(preds_all),torch.cat(tgts_all))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir",      default=DATA_DIR)
    p.add_argument("--ckpt-dir",      default=CKPT_DIR)
    p.add_argument("--resume",        action="store_true")
    p.add_argument("--checkpoint",    default=None)
    p.add_argument("--epochs",        type=int,   default=EPOCHS)
    p.add_argument("--batch-size",    type=int,   default=BATCH_SIZE)
    p.add_argument("--lr",            type=float, default=LR_MAX)
    p.add_argument("--seed",          type=int,   default=SEED)
    p.add_argument("--samples",       type=int,   default=SAMPLES_PER_EPOCH_CFG)
    p.add_argument("--no-amp",        action="store_true")
    p.add_argument("--rebuild-index", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    best_path    = os.path.join(args.ckpt_dir, "mpnet_best.pth")
    latest_path  = os.path.join(args.ckpt_dir, "mpnet_latest.pth")
    history_path = os.path.join(args.ckpt_dir, "training_history.csv")
    curves_path  = os.path.join(args.ckpt_dir, "training_curves.png")

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = AMP and not args.no_amp and device.type=="cuda"
    scaler  = torch.amp.GradScaler() if use_amp else None

    print(f"\n{'='*62}")
    print(f"  MPNet Training")
    print(f"{'='*62}")
    gpu = torch.cuda.get_device_name(0) if device.type=="cuda" else "none"
    print(f"  Device       : {device}  ({gpu})")
    print(f"  AMP          : {use_amp}")
    print(f"  Epochs       : {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"  History CSV  : {history_path}")
    print(f"  Curves PNG   : {curves_path}")

    print(f"\nPreparing dataset ...")
    train_ds, val_ds = make_splits(
        args.data_dir, val_fraction=VAL_FRACTION, seed=args.seed,
        samples_per_epoch=args.samples, force_rebuild_index=args.rebuild_index)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=device.type=="cuda",
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size*2, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=device.type=="cuda")

    model   = MPNet(dropout=DROPOUT).to(device)
    loss_fn = MPNetLoss(w_pos=0.6, w_dir=0.3, w_prog=0.1).to(device)
    print(f"  Model params : {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr/10,
                            weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.1,
        div_factor=10.0, final_div_factor=1e4, anneal_strategy="cos")

    start_epoch=0; best_val=float("inf"); no_improve=0

    resume_path = args.checkpoint or (latest_path if args.resume else None)
    if resume_path and os.path.exists(resume_path):
        start_epoch, _, best_val, _ = load_ckpt(resume_path, model, opt, sch, device)
        start_epoch += 1
        print(f"\n  Resumed from : {resume_path}  (epoch {start_epoch-1})")

    history = load_history(history_path)
    if history: print(f"  History loaded: {len(history)} epochs from CSV")

    print(f"\n{'='*90}")
    print(f"  {'Ep':>3}  {'TrLoss':>8}  {'VaLoss':>8}  "
          f"{'ErrPx':>7}  {'<10px%':>7}  {'<5px%':>6}  {'LR':>9}  {'Time':>6}")
    print(f"{'─'*90}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_ds.resample(epoch)

        tr_loss, tr_m = run_epoch(model, train_loader, opt, scaler,
                                  loss_fn, device, is_train=True, sch=sch)
        va_loss, va_m = run_epoch(model, val_loader, opt, scaler,
                                  loss_fn, device, is_train=False)

        lr      = opt.param_groups[0]["lr"]
        elapsed = time.time()-t0
        is_best = va_loss < best_val

        if is_best:
            best_val=va_loss; no_improve=0
            save_ckpt(best_path, model, opt, sch, epoch, va_loss, best_val, va_m)
            marker=" ★"
        else:
            no_improve+=1; marker=""

        save_ckpt(latest_path, model, opt, sch, epoch, va_loss, best_val, va_m)
        if (epoch+1)%SAVE_EVERY==0:
            save_ckpt(os.path.join(args.ckpt_dir,f"mpnet_epoch_{epoch+1}.pth"),
                      model, opt, sch, epoch, va_loss, best_val, va_m)

        # ── Save history + update plot every epoch ────────────────────────────
        row = {'epoch':epoch+1,'train_loss':tr_loss,'val_loss':va_loss,
               'avg_err_px':va_m['avg_err_px'],'pct_10px':va_m['pct_10px'],
               'pct_5px':va_m['pct_5px'],'lr':lr,'time_s':elapsed}
        save_row(history_path, row)
        history.append(row)
        plot_curves(history, curves_path)   # updates PNG every epoch

        print(f"  {epoch+1:>3}  {tr_loss:>8.5f}  {va_loss:>8.5f}  "
              f"{va_m['avg_err_px']:>7.2f}  {va_m['pct_10px']:>7.1f}  "
              f"{va_m['pct_5px']:>6.1f}  {lr:>9.2e}  {elapsed:>5.0f}s"
              +marker, flush=True)

        if no_improve>=PATIENCE_STOP:
            print(f"\n  Early stopping: {PATIENCE_STOP} epochs without improvement.")
            break

    plot_curves(history, curves_path)

    print(f"\n{'='*62}")
    print(f"  Training complete.")
    print(f"  Best val loss  : {best_val:.6f}  ({best_val*MAP_SIZE:.2f}px avg error)")
    print(f"  Best checkpoint: {best_path}")
    print(f"  Loss history   : {history_path}")
    print(f"  Training curves: {curves_path}")


if __name__=="__main__":
    main()