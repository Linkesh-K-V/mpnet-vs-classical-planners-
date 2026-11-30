# compare_all_planners.py
#
# Head-to-head comparison of 4 planners on 200 unseen test maps:
#   1. A*       — optimal grid search
#   2. RRT      — probabilistic single-tree
#   3. BiRRT*   — bidirectional RRT* (training oracle)
#   4. MPNet V3 — your trained neural planner
#
# ── CONFIG ────────────────────────────────────────────────────────────────────
MAPS_DIR     = "data/maps"
CKPT_PATH    = "checkpoints/mpnet_best.pth"
MODEL_DIR    = "mpnet_training"        # folder containing mpnet_model.py
NUM_MAPS     = 200
PAIRS        = 2
MAP_START    = 160000                  # unseen maps (>= training split)
MIN_DIST     = 40
SEED         = 42
# ── OUTPUT ───────────────────────────────────────────────────────────────────
OUT_RESULTS  = "comparison_results.png"
OUT_PATHS    = "comparison_paths.png"
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, math, time, random, importlib.util
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# ── Collision helpers (inlined for portability) ───────────────────────────────
def _pf(x, y, grid):
    xi, yi = int(round(x)), int(round(y))
    H, W = grid.shape
    if xi < 0 or xi >= W or yi < 0 or yi >= H: return False
    return grid[yi, xi] == 0

def _ef(x1, y1, x2, y2, grid, step=0.5):
    d = math.hypot(x2-x1, y2-y1)
    if d == 0: return _pf(x1, y1, grid)
    n = max(1, int(d / step))
    for i in range(n+1):
        t = i/n
        if not _pf(x1+t*(x2-x1), y1+t*(y2-y1), grid): return False
    return True

def _vp(path, grid):
    if not path or len(path) < 2: return False, 0
    for i in range(len(path)-1):
        if not _ef(path[i][0], path[i][1], path[i+1][0], path[i+1][1], grid):
            return False, i
    return True, -1

def _pl(path):
    if not path or len(path) < 2: return 0.0
    return sum(math.hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
               for i in range(len(path)-1))

MAP_SIZE = 100

# ── BiRRT* (inlined) ──────────────────────────────────────────────────────────
def _birrtstar(start, goal, grid, seed=0, max_iter=6000, eps=5.0,
               n_improve=500, goal_thresh=8.0):
    H, W = grid.shape
    class N:
        __slots__=('x','y','parent','cost')
        def __init__(self,x,y): self.x=x; self.y=y; self.parent=None; self.cost=0.
    def extend(nodes,coords,nc,rx,ry):
        d=np.hypot(coords[:nc,0]-rx,coords[:nc,1]-ry)
        ni=int(np.argmin(d)); nb=nodes[ni]
        dx,dy=rx-nb.x,ry-nb.y; dist=math.hypot(dx,dy)
        if dist<1e-9: return None
        s=min(eps,dist); nx2=nb.x+dx/dist*s; ny2=nb.y+dy/dist*s
        if not _ef(nb.x,nb.y,nx2,ny2,grid): return None
        nn=N(nx2,ny2); nn.parent=nb; nn.cost=nb.cost+s
        nodes.append(nn); coords[nc]=[nx2,ny2]
        return nn
    def extract(nA,nB):
        p=[]; c=nA
        while c: p.append((c.x,c.y)); c=c.parent
        p=p[::-1]; c=nB.parent
        while c: p.append((c.x,c.y)); c=c.parent
        return p
    if not _pf(start[0],start[1],grid) or not _pf(goal[0],goal[1],grid): return None
    rng=random.Random(seed)
    nA=[N(float(start[0]),float(start[1]))]; cA=np.empty((max_iter+2,2)); cA[0]=[start[0],start[1]]
    nB=[N(float(goal[0]),float(goal[1]))];  cB=np.empty((max_iter+2,2)); cB[0]=[goal[0],goal[1]]
    best=None; ni=0
    for it in range(max_iter):
        if best and ni>=n_improve: break
        rx=rng.uniform(0,W-1); ry=rng.uniform(0,H-1)
        na=extend(nA,cA,len(nA),rx,ry)
        if na:
            d=np.hypot(cB[:len(nB),0]-na.x,cB[:len(nB),1]-na.y)
            mi=int(np.argmin(d))
            if d[mi]<goal_thresh and _ef(na.x,na.y,nB[mi].x,nB[mi].y,grid):
                c=na.cost+nB[mi].cost+d[mi]
                if best is None or c<best[0]: best=(c,na,nB[mi]); ni=0
            else: ni+=1 if best else 0
        nA,nB=nB,nA; cA,cB=cB,cA
    if best: return extract(best[1],best[2])
    return None

# ── A* wrapper ────────────────────────────────────────────────────────────────
def _load_astar():
    for candidate in [os.path.join(MODEL_DIR, '..', 'astar.py'),
                      'astar.py', os.path.join(MODEL_DIR, 'astar.py')]:
        p = os.path.abspath(candidate)
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("astar", p)
            mod  = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.astar
    raise FileNotFoundError("astar.py not found")

def _load_rrt():
    for candidate in [os.path.join(MODEL_DIR, '..', 'rrt_improved.py'),
                      'rrt_improved.py', os.path.join(MODEL_DIR, 'rrt_improved.py')]:
        p = os.path.abspath(candidate)
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("rrt_mod", p)
            mod  = importlib.util.module_from_spec(spec)
            sys.path.insert(0, os.path.dirname(p))
            spec.loader.exec_module(mod)
            return mod.rrt
    raise FileNotFoundError("rrt_improved.py not found")

# ── MPNet loader ──────────────────────────────────────────────────────────────
def load_mpnet(model_dir, ckpt_path, device):
    spec = importlib.util.spec_from_file_location(
        "mpnet_model", os.path.join(model_dir, "mpnet_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.MPNet().to(device)
    ck = torch.load(ckpt_path, map_location=device)
    sd = ck.get('model_state_dict', ck)
    model.load_state_dict(sd, strict=False)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"  MPNet loaded: {n:,} params  [{ckpt_path}]")
    return model

# ── MPNet planner loop ────────────────────────────────────────────────────────
GOAL_THRESH = 8.0
MAX_STEPS   = 200
MAX_STUCK   = 10

def mpnet_plan(model, grid, start, goal, device, seed=0):
    grid_t  = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    rng     = random.Random(seed)
    current = [float(start[0]), float(start[1])]
    path    = [tuple(current)]
    stuck   = 0
    gx, gy  = float(goal[0]), float(goal[1])
    S       = float(MAP_SIZE)

    for step in range(MAX_STEPS):
        cx, cy       = current[0], current[1]
        dist_to_goal = math.hypot(cx-gx, cy-gy)

        if dist_to_goal <= GOAL_THRESH:
            if _ef(cx, cy, gx, gy, grid): path.append((gx, gy))
            return path, step

        if dist_to_goal <= GOAL_THRESH*2.5 and _ef(cx,cy,gx,gy,grid):
            path.append((gx, gy)); return path, step

        with torch.no_grad():
            st  = torch.tensor([[cx/S, cy/S, gx/S, gy/S,
                                 (gx-cx)/S, (gy-cy)/S]],
                               dtype=torch.float32, device=device)
            out = model(grid_t, st)
            nx  = float(out[0,0]) * MAP_SIZE
            ny  = float(out[0,1]) * MAP_SIZE

        nx = max(0.5, min(MAP_SIZE-1.5, nx))
        ny = max(0.5, min(MAP_SIZE-1.5, ny))

        if _ef(cx, cy, nx, ny, grid):
            if math.hypot(nx-gx, ny-gy) < dist_to_goal + 8.0:
                current = [nx, ny]; path.append(tuple(current))
                stuck = max(0, stuck-1); continue

        stuck += 1
        if stuck >= MAX_STUCK: return None, step

        goal_angle  = math.atan2(gy-cy, gx-cx)
        best_escape = None; best_score = float('-inf')
        for k in range(16):
            angle = goal_angle + (k-7.5) * math.pi/8
            scale = MAP_SIZE * 0.15 * (0.5 + rng.random()*0.5)
            ex    = max(0.5, min(MAP_SIZE-1.5, cx + scale*math.cos(angle)))
            ey    = max(0.5, min(MAP_SIZE-1.5, cy + scale*math.sin(angle)))
            if _ef(cx, cy, ex, ey, grid):
                score = math.cos(angle-goal_angle)
                if score > best_score: best_score=score; best_escape=(ex,ey)
        if best_escape: current=list(best_escape); path.append(tuple(current))

    return None, MAX_STEPS

# ── Map/pair helpers ──────────────────────────────────────────────────────────
def get_pairs(grid, n, min_dist=MIN_DIST, margin=8, seed=SEED):
    H, W = grid.shape
    rng  = random.Random(seed)
    free = [(x,y) for y in range(margin, H-margin)
                  for x in range(margin, W-margin) if grid[y,x]==0]
    if len(free) < 2: return []
    pairs=[]; att=0
    while len(pairs)<n and att<5000:
        att+=1; s=rng.choice(free); g=rng.choice(free)
        if math.hypot(s[0]-g[0],s[1]-g[1])>=min_dist and (s,g) not in pairs:
            pairs.append((s,g))
    return pairs

def load_map(map_id):
    p = os.path.join(MAPS_DIR, f"map_{map_id}.npy")
    return np.load(p)

# ── Per-planner evaluation ────────────────────────────────────────────────────
def run_planner(name, plan_fn, map_ids, rng_seed):
    results = []
    rng = random.Random(rng_seed)
    for i, mid in enumerate(map_ids):
        grid = load_map(mid)
        pairs = get_pairs(grid, PAIRS)
        for (s, g) in pairs:
            t0   = time.perf_counter()
            raw  = plan_fn(grid, s, g, rng.randint(0, 9999))
            dt   = (time.perf_counter() - t0) * 1000

            # Normalise return: some planners return (path, steps), some just path
            if isinstance(raw, tuple): path, steps = raw
            else:                      path, steps  = raw, (len(raw)-1 if raw else 0)

            if path and len(path) >= 2:
                ok, _ = _vp(path, grid)
                if ok:
                    sg_dist = math.hypot(g[0]-s[0], g[1]-s[1])
                    results.append({
                        'success': True, 'col_free': True,
                        'length': _pl(path), 'time_ms': dt,
                        'steps': steps, 'sg_dist': sg_dist,
                        'map_id': mid, 'start': s, 'goal': g, 'path': path
                    })
                    continue
            sg_dist = math.hypot(g[0]-s[0], g[1]-s[1])
            results.append({'success': False, 'col_free': False,
                            'length': 0, 'time_ms': dt, 'steps': steps,
                            'sg_dist': sg_dist, 'map_id': mid,
                            'start': s, 'goal': g, 'path': None})

        if (i+1) % 50 == 0 or (i+1) == len(map_ids):
            done    = (i+1) * PAIRS
            total   = len(map_ids) * PAIRS
            success = sum(1 for r in results if r['success'])
            print(f"    {name:10s} {done:4d}/{total}  success={success/done*100:.1f}%")
    return results

def summarize(results):
    total   = len(results)
    success = [r for r in results if r['success']]
    n_s     = len(success)
    return {
        'success_rate':  n_s / total * 100 if total else 0,
        'col_free_rate': n_s / total * 100 if total else 0,
        'avg_length':    np.mean([r['length'] for r in success]) if success else 0,
        'avg_time':      np.mean([r['time_ms'] for r in results]),
        'avg_steps':     np.mean([r['steps']   for r in success]) if success else 0,
        'n_success':     n_s, 'n_total': total,
    }

# ── Plotting ──────────────────────────────────────────────────────────────────
COLORS = {
    'A*':      '#4CAF50',
    'RRT':     '#FF9800',
    'BiRRT*':  '#2196F3',
    'MPNet V3':'#E91E63',
}
BG     = '#1a1a2e'
PANEL  = '#16213e'
GRID_C = '#0f3460'
TEXT   = '#e0e0e0'

def _ax(ax, title=''):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values(): sp.set_color(GRID_C)
    ax.yaxis.label.set_color(TEXT); ax.xaxis.label.set_color(TEXT)
    if title: ax.set_title(title, color=TEXT, fontsize=9, fontweight='bold', pad=6)
    ax.grid(True, color=GRID_C, lw=0.4, alpha=0.6)

def bar_group(ax, names, vals, title, ylabel, pct=False, higher=True):
    _ax(ax, title)
    xs  = np.arange(len(names))
    clr = [COLORS[n] for n in names]
    bars = ax.bar(xs, vals, color=clr, width=0.6, edgecolor='none')
    ax.set_xticks(xs); ax.set_xticklabels(names, color=TEXT, fontsize=8)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=8)
    best = max(vals) if higher else min(vals)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                f"{v:.1f}{'%' if pct else ''}",
                ha='center', va='bottom', color=TEXT, fontsize=8, fontweight='bold')
        if v == best: b.set_edgecolor('gold'); b.set_linewidth(1.5)

def plot_results(summaries, path=OUT_RESULTS):
    names = list(summaries.keys())
    fig   = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.suptitle('Planner Comparison — MPNet V3 vs Classical Algorithms',
                 color=TEXT, fontsize=14, fontweight='bold', y=0.98)
    gs    = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                              left=0.06, right=0.97, top=0.92, bottom=0.28)

    # Row 1
    ax0 = fig.add_subplot(gs[0,0])
    bar_group(ax0, names, [summaries[n]['success_rate']  for n in names],
              'Success Rate', 'Success %', pct=True)
    ax0.set_ylim(0, 110)

    ax1 = fig.add_subplot(gs[0,1])
    bar_group(ax1, names, [summaries[n]['col_free_rate'] for n in names],
              'Collision-Free Rate', '%', pct=True)
    ax1.set_ylim(0, 110)

    ax2 = fig.add_subplot(gs[0,2])
    bar_group(ax2, names, [summaries[n]['avg_length']    for n in names],
              'Avg Path Length', 'px', higher=False)

    # Row 2
    ax3 = fig.add_subplot(gs[1,0])
    bar_group(ax3, names, [summaries[n]['avg_time']      for n in names],
              'Avg Planning Time', 'ms', higher=False)

    ax4 = fig.add_subplot(gs[1,1])
    # Success rate by difficulty
    _ax(ax4, 'Success Rate by Difficulty')
    cats   = ['Easy\n0-50px', 'Med\n50-80px', 'Hard\n80+px']
    bounds = [(0,50),(50,80),(80,1e9)]
    xs     = np.arange(len(cats)); w = 0.2
    for i, n in enumerate(names):
        data = summaries[n]['_raw']
        vals = []
        for lo, hi in bounds:
            sub = [r for r in data if lo <= r['sg_dist'] < hi]
            vals.append(sum(1 for r in sub if r['success'])/len(sub)*100 if sub else 0)
        ax4.bar(xs + (i-1.5)*w, vals, width=w, color=COLORS[n], label=n, edgecolor='none')
    ax4.set_xticks(xs); ax4.set_xticklabels(cats, color=TEXT, fontsize=7)
    ax4.set_ylabel('Success %', color=TEXT, fontsize=8)
    ax4.set_ylim(0, 110)
    ax4.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C)

    # Summary table
    ax5 = fig.add_subplot(gs[1,2])
    ax5.set_facecolor(PANEL)
    ax5.axis('off')
    cols  = ['Planner', 'Success', 'Col-Free', 'Avg Len', 'Avg Time']
    rows  = []
    for n in names:
        s = summaries[n]
        rows.append([n,
                     f"{s['success_rate']:.1f}%",
                     f"{s['col_free_rate']:.1f}%",
                     f"{s['avg_length']:.1f}px",
                     f"{s['avg_time']:.1f}ms"])
    tbl = ax5.table(cellText=rows, colLabels=cols,
                    cellLoc='center', loc='center',
                    bbox=[0.0, 0.05, 1.0, 0.9])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor('#0d1b2a' if r==0 else PANEL)
        cell.set_text_props(color='gold' if r==0 else TEXT)
        cell.set_edgecolor(GRID_C)
    ax5.set_title('Summary Table', color=TEXT, fontsize=9, fontweight='bold', pad=6)

    # Path length vs S-G distance scatter (bottom strip)
    ax_sc = fig.add_axes([0.06, 0.04, 0.88, 0.19], facecolor=PANEL)
    _ax(ax_sc, 'Path Length vs Start-Goal Distance  (successful paths)')
    for n in names:
        data = summaries[n]['_raw']
        succ = [r for r in data if r['success']]
        if succ:
            xs2 = [r['sg_dist'] for r in succ]
            ys2 = [r['length']  for r in succ]
            ax_sc.scatter(xs2, ys2, s=6, color=COLORS[n], alpha=0.5, label=n)
    sg_range = np.linspace(0, 100, 100)
    ax_sc.plot(sg_range, sg_range, '--', color='white', lw=0.8, alpha=0.4, label='ideal (straight)')
    ax_sc.set_xlabel('S-G distance (px)', color=TEXT, fontsize=8)
    ax_sc.set_ylabel('Path length (px)',  color=TEXT, fontsize=8)
    ax_sc.legend(fontsize=7, labelcolor=TEXT, facecolor=PANEL, edgecolor=GRID_C, ncol=5)

    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved → {path}")

def plot_paths(all_results, path=OUT_PATHS):
    """Show 6 maps: for each map, overlay all planners' paths side by side."""
    # Pick 6 maps where all planners succeeded at least once
    names     = list(all_results.keys())
    ref_name  = 'BiRRT*' if 'BiRRT*' in names else names[0]
    ref_data  = all_results[ref_name]

    # Group ref results by map
    from collections import defaultdict
    ref_by_map = defaultdict(list)
    for r in ref_data:
        if r['success']: ref_by_map[r['map_id']].append(r)

    sample_maps = [mid for mid, rs in ref_by_map.items() if rs][:6]
    if not sample_maps:
        print("  No maps with successful paths found for plot_paths.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 11), facecolor=BG)
    fig.suptitle('Example Paths — All 4 Planners on the Same 6 Maps',
                 color=TEXT, fontsize=13, fontweight='bold')

    for idx, mid in enumerate(sample_maps):
        ax  = axes[idx//3][idx%3]
        ax.set_facecolor('#0a0a14')
        ax.tick_params(colors=TEXT, labelsize=7)
        for sp in ax.spines.values(): sp.set_color(GRID_C)

        # Draw map
        grid = load_map(mid)
        rgb  = np.stack([grid.astype(np.uint8)*180]*3, -1)
        ax.imshow(rgb, origin='upper', extent=[0,100,100,0])

        # Use the first successful pair from ref planner for this map
        ref_r = ref_by_map[mid][0]
        s, g  = ref_r['start'], ref_r['goal']

        # Draw each planner's path on this same (start, goal)
        for n in names:
            data    = all_results[n]
            matches = [r for r in data if r['map_id']==mid
                       and r['start']==s and r['goal']==g and r['success']]
            if matches:
                pts = matches[0]['path']
                xs2 = [p[0] for p in pts]; ys2 = [p[1] for p in pts]
                ax.plot(xs2, ys2, '-', color=COLORS[n], lw=1.5, alpha=0.8, label=n)

        # Start / goal markers
        ax.scatter(*s, s=80, c='cyan',  marker='s', zorder=10)
        ax.scatter(*g, s=80, c='gold',  marker='*', zorder=10)

        sg = math.hypot(g[0]-s[0], g[1]-s[1])
        ax.set_title(f"Map {mid} | {sg:.0f}px", color=TEXT, fontsize=8)
        ax.set_xlim(0,100); ax.set_ylim(100,0)

    # Legend
    handles = [Line2D([0],[0], color=COLORS[n], lw=2, label=n) for n in names]
    handles += [Line2D([0],[0], marker='s', color='w', markerfacecolor='cyan',
                       markersize=7, label='Start', linestyle='None'),
                Line2D([0],[0], marker='*', color='w', markerfacecolor='gold',
                       markersize=10, label='Goal', linestyle='None')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               facecolor=PANEL, edgecolor=GRID_C, labelcolor=TEXT, fontsize=9,
               bbox_to_anchor=(0.5, 0.01))

    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved → {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Planner Comparison: MPNet V3 vs A* vs RRT vs BiRRT*")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device : {device}")

    # Sample map IDs (unseen)
    rng      = random.Random(SEED)
    all_ids  = list(range(MAP_START, MAP_START + 12000))
    map_ids  = sorted(rng.sample(all_ids, NUM_MAPS))

    # Load planners
    print("\n  Loading planners ...")
    astar_fn = _load_astar()
    rrt_fn   = _load_rrt()
    mpnet    = load_mpnet(MODEL_DIR, CKPT_PATH, device)

    def plan_astar(grid, s, g, seed):
        # A* takes int tuples
        si = (int(round(s[0])), int(round(s[1])))
        gi = (int(round(g[0])), int(round(g[1])))
        path = astar_fn(grid, si, gi)
        if path:
            return [(float(p[0]), float(p[1])) for p in path], len(path)-1
        return None, 0

    def plan_rrt(grid, s, g, seed):
        path = rrt_fn(s, g, grid, seed=seed)
        if path: return path, len(path)-1
        return None, 0

    def plan_birrt(grid, s, g, seed):
        path = _birrtstar(s, g, grid, seed=seed)
        if path: return path, len(path)-1
        return None, 0

    def plan_mpnet(grid, s, g, seed):
        return mpnet_plan(mpnet, grid, s, g, device, seed=seed)

    planners = {
        'A*':       plan_astar,
        'RRT':      plan_rrt,
        'BiRRT*':   plan_birrt,
        'MPNet V3': plan_mpnet,
    }

    all_results  = {}
    all_summaries = {}

    for name, fn in planners.items():
        print(f"\n  [ {name} ]")
        results = run_planner(name, fn, map_ids, SEED)
        s       = summarize(results)
        s['_raw'] = results           # keep raw for difficulty plot
        all_results[name]   = results
        all_summaries[name] = s

    # Print table
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    fmt = "  {:<12s}  {:>9s}  {:>10s}  {:>10s}  {:>10s}"
    print(fmt.format("Planner", "Success%", "Col-Free%", "AvgLen px", "AvgTime ms"))
    print("  " + "-"*56)
    for n, s in all_summaries.items():
        print(fmt.format(n,
            f"{s['success_rate']:.1f}%",
            f"{s['col_free_rate']:.1f}%",
            f"{s['avg_length']:.1f}",
            f"{s['avg_time']:.1f}"))

    print("\n  Generating plots ...")
    plot_results(all_summaries)
    plot_paths(all_results)
    print("\n  Done.")

if __name__ == '__main__':
    main()