# eval_my_model.py
#
# Simple evaluation of YOUR MPNet model on 200 unseen maps.
# No friend model, no BiRRT* comparison — just your model.
#
# RUN:
#   python eval_my_model.py
#
# OUTPUT:
#   eval_results.png   — bar charts + path visualizations
#   Console table      — success rate, collision-free %, avg path, avg time

import os, sys, math, time, random, importlib.util, inspect
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── CONFIG — change these if your paths differ ────────────────────────────────
MAPS_DIR    = "data/maps"
CKPT_PATH   = os.path.join("checkpoints", "mpnet_best.pth")
MODEL_DIR   = "mpnet_training"             # folder containing mpnet_model.py
NUM_MAPS    = 200
PAIRS       = 2                # start-goal pairs per map
MAP_START   = 160000           # use maps 160000+ (unseen during training)
SEED        = 99
MIN_DIST    = 40
MARGIN      = 8
MAP_SIZE    = 100
# ─────────────────────────────────────────────────────────────────────────────


# ── Collision helpers ─────────────────────────────────────────────────────────
def _pf(x, y, g):
    cx, cy = int(math.floor(x)), int(math.floor(y))
    if cx < 0 or cy < 0 or cx >= g.shape[1] or cy >= g.shape[0]: return False
    return g[cy, cx] == 0

def _ef(x1, y1, x2, y2, g, step=0.5):
    d = math.hypot(x2-x1, y2-y1)
    if d < 1e-9: return _pf(x1, y1, g)
    n = max(1, int(math.ceil(d/step)))
    for i in range(n+1):
        t = i/n
        if not _pf(x1+(x2-x1)*t, y1+(y2-y1)*t, g): return False
    return True

def _vp(path, g):
    if not path or len(path) < 2: return False
    for p in path:
        if not _pf(p[0], p[1], g): return False
    for i in range(len(path)-1):
        if not _ef(path[i][0], path[i][1], path[i+1][0], path[i+1][1], g): return False
    return True

def _pl(path):
    if not path or len(path) < 2: return 0.0
    return sum(math.hypot(path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
               for i in range(1, len(path)))


# ── Load model ────────────────────────────────────────────────────────────────
def load_model(model_dir, ckpt_path, device):
    spec = importlib.util.spec_from_file_location(
        "mpnet_model", os.path.join(model_dir, "mpnet_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Auto-detect V1 (forward takes map+state) vs old (map+current+goal)
    params = list(inspect.signature(mod.MPNet.forward).parameters.keys())
    arch   = 'new' if len(params) <= 3 else 'old'

    model = mod.MPNet().to(device)
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"  Loaded: {ckpt_path}")
    print(f"  Arch  : {arch}   Params: {n:,}")
    return model, arch


# ── MPNet planner ─────────────────────────────────────────────────────────────
GOAL_THRESH = 8.0
MAX_STEPS   = 200
MAX_STUCK   = 10

def mpnet_plan(model, arch, grid, start, goal, device, seed=0):
    grid_t  = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    rng     = random.Random(seed)
    current = [float(start[0]), float(start[1])]
    path    = [tuple(current)]
    stuck   = 0
    gx, gy  = float(goal[0]), float(goal[1])

    for step in range(MAX_STEPS):
        cx, cy       = current[0], current[1]
        dist_to_goal = math.hypot(cx-gx, cy-gy)

        if dist_to_goal <= GOAL_THRESH:
            if _ef(cx, cy, gx, gy, grid): path.append((gx, gy))
            return path, step

        if dist_to_goal <= GOAL_THRESH*2.5 and _ef(cx, cy, gx, gy, grid):
            path.append((gx, gy))
            return path, step

        with torch.no_grad():
            if arch == 'new':
                S  = float(MAP_SIZE)
                st = torch.tensor([[cx/S, cy/S, gx/S, gy/S,
                                    (gx-cx)/S, (gy-cy)/S]],
                                  dtype=torch.float32, device=device)
                out = model(grid_t, st)
                nx, ny = float(out[0,0])*MAP_SIZE, float(out[0,1])*MAP_SIZE
            else:
                ct  = torch.tensor([[cx, cy]], dtype=torch.float32, device=device)
                gt  = torch.tensor([[gx, gy]], dtype=torch.float32, device=device)
                out = model(grid_t, ct, gt)
                nx, ny = float(out[0,0]), float(out[0,1])

        nx = max(0.5, min(MAP_SIZE-1.5, nx))
        ny = max(0.5, min(MAP_SIZE-1.5, ny))

        if _ef(cx, cy, nx, ny, grid):
            if math.hypot(nx-gx, ny-gy) < dist_to_goal + 8.0:
                current = [nx, ny]; path.append(tuple(current))
                stuck = max(0, stuck-1); continue

        stuck += 1
        if stuck >= MAX_STUCK: return None, step

        ga = math.atan2(gy-cy, gx-cx)
        best = None; best_sc = float('-inf')
        for k in range(16):
            a  = ga + (k-7.5)*math.pi/8
            sc = MAP_SIZE*0.15*(0.5+rng.random()*0.5)
            ex = max(0.5, min(MAP_SIZE-1.5, cx+sc*math.cos(a)))
            ey = max(0.5, min(MAP_SIZE-1.5, cy+sc*math.sin(a)))
            if _ef(cx, cy, ex, ey, grid):
                s2 = math.cos(a-ga)
                if s2 > best_sc: best_sc=s2; best=(ex,ey)
        if best: current=list(best); path.append(tuple(current))

    return None, MAX_STEPS


# ── Get start-goal pairs ──────────────────────────────────────────────────────
def get_pairs(grid, n, seed=0):
    H, W = grid.shape
    rng  = random.Random(seed)
    free = [(x,y) for y in range(MARGIN, H-MARGIN)
                  for x in range(MARGIN, W-MARGIN) if grid[y,x]==0]
    if len(free) < 2: return []
    pairs = []; att = 0
    while len(pairs) < n and att < 5000:
        att += 1
        s = rng.choice(free); g = rng.choice(free)
        if math.hypot(s[0]-g[0],s[1]-g[1]) >= MIN_DIST and (s,g) not in pairs:
            pairs.append((s,g))
    return pairs


# ── Run evaluation ────────────────────────────────────────────────────────────
def run_eval(model, arch, device):
    rng     = random.Random(SEED)
    pool    = list(range(MAP_START, 172000))
    rng.shuffle(pool)
    map_ids = pool[:NUM_MAPS]

    results = []
    print(f"\n  Evaluating on {NUM_MAPS} maps × {PAIRS} pairs "
          f"= {NUM_MAPS*PAIRS} queries ...")
    print(f"  {'Map':>6}  {'Done':>6}  {'Success%':>9}  {'ColFree%':>9}")
    print(f"  {'─'*40}")

    for i, mid in enumerate(map_ids):
        fp = os.path.join(MAPS_DIR, f"map_{mid}.npy")
        if not os.path.exists(fp): continue
        grid  = np.load(fp).astype(np.int8)
        pairs = get_pairs(grid, PAIRS, seed=mid*7+SEED)

        for pi, (s, g) in enumerate(pairs):
            t0 = time.perf_counter()
            path, steps = mpnet_plan(model, arch, grid, s, g, device,
                                     seed=mid*100+pi+SEED)
            ms  = (time.perf_counter()-t0)*1000
            ok  = path is not None and len(path) >= 2
            col = _vp(path, grid) if ok else False
            results.append({
                'map_id': mid, 'success': ok, 'col_free': col,
                'length': _pl(path) if ok else 0.0,
                'time_ms': ms, 'steps': steps,
                'sg_dist': math.hypot(s[0]-g[0], s[1]-g[1]),
                'start': s, 'goal': g, 'path': path, 'grid': grid,
            })

        if (i+1) % 50 == 0 or (i+1) == NUM_MAPS:
            succ = [r for r in results if r['success']]
            col  = [r for r in succ   if r['col_free']]
            print(f"  {mid:>6}  {i+1:>5}/{NUM_MAPS}  "
                  f"{len(succ)/len(results)*100:>8.1f}%  "
                  f"{len(col)/max(len(succ),1)*100:>8.1f}%")

    return results


# ── Plots ─────────────────────────────────────────────────────────────────────
BG  = '#0f0f1a'
BG2 = '#1a1a2e'
C   = '#4CAF50'   # your model color

def _style(ax, title):
    ax.set_facecolor(BG2)
    ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
    ax.grid(axis='y', color='#ffffff22', linewidth=0.7)
    ax.tick_params(colors='#aaa', labelsize=9)
    for sp in ax.spines.values(): sp.set_color('#333')

def make_plots(results, out='eval_results.png'):
    succ  = [r for r in results if r['success']]
    col   = [r for r in succ   if r['col_free']]
    n     = len(results)

    # ── Summary numbers ───────────────────────────────────────────────────────
    sr    = len(succ)/max(n,1)*100
    cfr   = len(col)/max(len(succ),1)*100
    apl   = float(np.mean([r['length']  for r in succ]))  if succ else 0
    atm   = float(np.mean([r['time_ms'] for r in results]))
    asts  = float(np.mean([r['steps']   for r in succ]))  if succ else 0
    dists = [r['sg_dist'] for r in succ]
    lens  = [r['length']  for r in succ]
    steps = [r['steps']   for r in succ]
    times = [r['time_ms'] for r in results]

    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            hspace=0.55, wspace=0.38,
                            top=0.92, bottom=0.05, left=0.05, right=0.97)

    # ── Row 1: key metrics as big bar-style gauge ─────────────────────────────
    def gauge(ax, val, label, unit='%', vmax=100, good_thresh=None):
        _style(ax, label)
        ax.barh([0], [val], color=C, height=0.4, edgecolor='#222')
        ax.barh([0], [vmax], color='#333', height=0.4, edgecolor='#111', zorder=0)
        ax.set_xlim(0, vmax*1.05)
        ax.set_yticks([])
        ax.set_xlabel(unit, color='#aaa', fontsize=9)
        color = '#FFD700' if good_thresh is None or val >= good_thresh else '#FF5555'
        ax.text(val/2, 0, f"{val:.1f}{unit}",
                ha='center', va='center', color=color,
                fontsize=22, fontweight='bold')
        if good_thresh:
            ax.axvline(good_thresh, color='#FFD700', linewidth=1.5,
                       linestyle='--', alpha=0.7)

    gauge(fig.add_subplot(gs[0,0]), sr,  'Success Rate',       '%',  100, 90)
    gauge(fig.add_subplot(gs[0,1]), cfr, 'Collision-Free Rate','%',  100, 98)
    gauge(fig.add_subplot(gs[0,2]), apl, 'Avg Path Length',    ' px', max(apl*1.5,100), None)

    # ── Row 2: distributions ──────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1,0])
    _style(ax4, 'Planning Time Distribution')
    ax4.hist(times, bins=30, color=C, edgecolor='#222', alpha=0.85)
    ax4.axvline(atm, color='#FFD700', linewidth=1.5, linestyle='--',
                label=f'Mean {atm:.0f}ms')
    ax4.set_xlabel('Time (ms)', color='#aaa', fontsize=9)
    ax4.set_ylabel('Count',     color='#aaa', fontsize=9)
    ax4.legend(fontsize=9, facecolor=BG2, labelcolor='white', framealpha=0.8)

    ax5 = fig.add_subplot(gs[1,1])
    _style(ax5, 'Steps to Goal Distribution')
    if steps:
        ax5.hist(steps, bins=25, color=C, edgecolor='#222', alpha=0.85)
        ax5.axvline(asts, color='#FFD700', linewidth=1.5, linestyle='--',
                    label=f'Mean {asts:.0f}')
        ax5.set_xlabel('Steps',  color='#aaa', fontsize=9)
        ax5.set_ylabel('Count',  color='#aaa', fontsize=9)
        ax5.legend(fontsize=9, facecolor=BG2, labelcolor='white', framealpha=0.8)

    ax6 = fig.add_subplot(gs[1,2])
    _style(ax6, 'Path Length vs S-G Distance')
    if dists:
        ax6.scatter(dists, lens, color=C, alpha=0.4, s=16)
        mx = max(dists)
        ax6.plot([0,mx],[0,mx],'--',color='#555',linewidth=1,label='ideal (straight)')
        ax6.set_xlabel('S-G distance (px)', color='#aaa', fontsize=9)
        ax6.set_ylabel('Path length (px)',  color='#aaa', fontsize=9)
        ax6.legend(fontsize=8, facecolor=BG2, labelcolor='white', framealpha=0.8)

    # ── Row 3: per-difficulty bars + summary table ────────────────────────────
    ax7 = fig.add_subplot(gs[2, :2])
    _style(ax7, 'Success Rate by Difficulty')
    bins   = [(0,50,'Easy\n0-50px'), (50,80,'Med\n50-80px'), (80,200,'Hard\n80-200px')]
    labels = [b[2] for b in bins]
    sr_bins= []
    for lo, hi, _ in bins:
        sub  = [r for r in results if lo <= r['sg_dist'] < hi]
        s_   = [r for r in sub if r['success']]
        sr_bins.append(len(s_)/max(len(sub),1)*100)
    bars = ax7.bar(labels, sr_bins, color=C, width=0.4, edgecolor='#222')
    for bar, val in zip(bars, sr_bins):
        ax7.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f'{val:.0f}%', ha='center', va='bottom',
                 color='white', fontsize=13, fontweight='bold')
    ax7.set_ylim(0, 115)
    ax7.set_ylabel('Success %', color='#aaa', fontsize=9)

    # Summary table
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis('off')
    rows = [
        ['Metric', 'Value'],
        ['Maps evaluated', f'{n}'],
        ['Success Rate',   f'{sr:.1f}%'],
        ['Collision-Free', f'{cfr:.1f}%'],
        ['Avg Path',       f'{apl:.1f}px'],
        ['Avg Time',       f'{atm:.1f}ms'],
        ['Avg Steps',      f'{asts:.1f}'],
    ]
    tbl = ax8.table(cellText=rows[1:], colLabels=rows[0],
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(12); tbl.scale(1.2, 2.2)
    for (r,c), cell in tbl.get_celld().items():
        cell.set_facecolor(BG2 if r%2==0 else '#12122a')
        cell.set_text_props(color='white')
        cell.set_edgecolor('#333')
        if r == 0:
            cell.set_facecolor('#1e1e3f')
            cell.set_text_props(color='#FFD700', fontweight='bold')

    fig.suptitle('MPNet (V3) — Path Planning Evaluation',
                 color='white', fontsize=15, fontweight='bold')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f"  Saved → {out}")


def plot_paths(results, out='eval_paths.png', n=6):
    succ = [r for r in results if r['success']]
    if not succ: return
    rng  = random.Random(7)
    rng.shuffle(succ)
    examples = succ[:n]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.patch.set_facecolor(BG)
    axes = axes.flatten()

    for ax, r in zip(axes, examples):
        grid = r['grid']
        ax.imshow(np.stack([grid.astype(np.uint8)*200]*3,-1),
                  origin='upper', alpha=0.7)
        ax.set_facecolor('#050510')

        if r['path']:
            xs = [p[0] for p in r['path']]
            ys = [p[1] for p in r['path']]
            ax.plot(xs, ys, color=C, linewidth=2.5, alpha=0.9, zorder=5)
            ax.plot(xs[1:-1], ys[1:-1], 'o', color=C,
                    markersize=3, alpha=0.5, zorder=6)

        s, g = r['start'], r['goal']
        ax.plot(s[0], s[1], 's', color='#00E5FF', markersize=11,
                markeredgecolor='white', zorder=10)
        ax.plot(g[0], g[1], '*', color='#FFD700', markersize=15,
                markeredgecolor='white', zorder=10)

        cf  = '✓ collision-free' if r['col_free'] else '✗ collision!'
        ax.set_title(
            f"Map {r['map_id']}  |  {r['sg_dist']:.0f}px  |  "
            f"{len(r['path'])} pts  |  {cf}",
            color='white', fontsize=9, fontweight='bold')
        ax.set_xlim(-2,102); ax.set_ylim(102,-2)
        ax.tick_params(colors='#444', labelsize=7)
        for sp in ax.spines.values(): sp.set_color('#333')

    legend = [
        Line2D([0],[0], color=C, lw=2.5, label='MPNet path'),
        Line2D([0],[0], marker='s', color='w', markerfacecolor='#00E5FF',
               markersize=10, linestyle='None', label='Start'),
        Line2D([0],[0], marker='*', color='w', markerfacecolor='#FFD700',
               markersize=13, linestyle='None', label='Goal'),
    ]
    fig.legend(handles=legend, loc='lower center', ncol=3,
               facecolor=BG2, labelcolor='white', fontsize=11,
               framealpha=0.9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle('MPNet (V3) — Example Paths on 6 Maps',
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f"  Saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*55}")
    print(f"  MPNet Evaluation")
    print(f"{'='*55}")
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {CKPT_PATH}")
    print(f"  Model dir  : {MODEL_DIR}")

    if not os.path.exists(CKPT_PATH):
        print(f"\n  ERROR: checkpoint not found: {CKPT_PATH}")
        sys.exit(1)
    if not os.path.exists(os.path.join(MODEL_DIR, "mpnet_model.py")):
        print(f"\n  ERROR: mpnet_model.py not found in {MODEL_DIR}")
        sys.exit(1)

    model, arch = load_model(MODEL_DIR, CKPT_PATH, device)
    results     = run_eval(model, arch, device)

    # ── Console summary ───────────────────────────────────────────────────────
    succ = [r for r in results if r['success']]
    col  = [r for r in succ   if r['col_free']]
    n    = len(results)
    print(f"\n{'='*55}")
    print(f"  RESULTS  ({NUM_MAPS} maps × {PAIRS} = {n} queries)")
    print(f"{'='*55}")
    print(f"  Success Rate     : {len(succ)/max(n,1)*100:.1f}%  ({len(succ)}/{n})")
    print(f"  Collision-Free   : {len(col)/max(len(succ),1)*100:.1f}%  ({len(col)}/{len(succ)})")
    print(f"  Avg Path Length  : {np.mean([r['length']  for r in succ]):.1f}px" if succ else "  Avg Path Length  : N/A")
    print(f"  Avg Planning Time: {np.mean([r['time_ms'] for r in results]):.1f}ms")
    print(f"  Avg Steps        : {np.mean([r['steps']   for r in succ]):.1f}" if succ else "  Avg Steps        : N/A")

    print(f"\n  Generating plots ...")
    make_plots(results)
    plot_paths(results)

    print(f"\n{'='*55}")
    print(f"  Done!")
    print(f"  → eval_results.png")
    print(f"  → eval_paths.png")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()