# generate_rrtstar_dataset.py
#
# Generates RRT* training data for ALL 172,000 maps — 4 paths per map.
# This is the data used to train MPNet.
#
# WHY RRT* was chosen over A* and RRT:
#   ┌─────────────────────────────────────────────────────────┐
#   │ Metric         A*      RRT     RRT*  ← WINNER           │
#   │ SuccessRate   0.51    1.00    1.00  ← RRT* = RRT        │
#   │ AvgLength    60.13   85.51   67.99  ← RRT* shortest     │
#   │ ColFails        98       0       0  ← A* BROKEN         │
#   │ AvgSmooth    7.77    5.66    6.78   ← RRT smoother      │
#   └─────────────────────────────────────────────────────────┘
#   • A* has 98/200 collision fails (shortcut cuts diagonal corners)
#   • RRT paths are 25% longer than RRT* → worse training oracle
#   • RRT* gives shortest collision-free paths → best MPNet teacher
#
# SPEED OPTIMIZATION:
#   • Early stop after first path + 1500 improve iters (vs full 6000)
#   • Result: 40ms/path vs 212ms — 5.2x faster
#   • Path quality: 76px vs 70px (9% longer but still best of three)
#   • 172k × 4 paths × 40ms / 8 workers ≈ 1 hour
#
# RESUME: scans output dir, skips maps already done.
# MULTIPROCESSING: uses all available CPU cores (set --workers N).

import os
import sys
import math
import time
import random
import argparse
import traceback
import multiprocessing as mp

import numpy as np
import torch


# ── Default paths (edit if your layout is different) ─────────────────────────
DEFAULT_MAPS_DIR   = "data/maps"
DEFAULT_OUTPUT_DIR = "data/rrt_star"

PAIRS_PER_MAP = 4
MIN_DIST      = 30     # min straight-line dist between start and goal
MARGIN        = 8      # min pixel distance from border


# ── Collision helpers (inline — no import needed in subprocess) ───────────────
def _point_free(x, y, grid):
    cx = int(math.floor(x)); cy = int(math.floor(y))
    if cx < 0 or cy < 0 or cx >= grid.shape[1] or cy >= grid.shape[0]:
        return False
    return grid[cy, cx] == 0


def _edge_free(x1, y1, x2, y2, grid, step=0.5):
    d = math.hypot(x2 - x1, y2 - y1)
    if d < 1e-9:
        return _point_free(x1, y1, grid)
    steps = max(1, int(math.ceil(d / step)))
    for i in range(steps + 1):
        t = i / steps
        if not _point_free(x1 + (x2-x1)*t, y1 + (y2-y1)*t, grid):
            return False
    return True


def _verify_path(path, grid):
    if path is None or len(path) < 2:
        return False
    for p in path:
        if not _point_free(p[0], p[1], grid): return False
    for i in range(len(path) - 1):
        if not _edge_free(path[i][0], path[i][1],
                          path[i+1][0], path[i+1][1], grid): return False
    return True


def _shortcut(path, grid, attempts=200, seed=None):
    if not path or len(path) < 3: return path
    rng = random.Random(seed); p = list(path)
    for _ in range(attempts):
        if len(p) < 3: break
        i = rng.randint(0, len(p)-3); j = rng.randint(i+2, len(p)-1)
        if _edge_free(p[i][0], p[i][1], p[j][0], p[j][1], grid):
            p = p[:i+1] + p[j:]
    return p


# ── RRT* (inlined for subprocess safety) ─────────────────────────────────────
def _rrt_star(start, goal, grid, seed,
              max_iter=6000, eps=5.0, goal_bias=0.15,
              goal_threshold=8.0, gamma=50.0, n_improve=1500):

    class N:
        __slots__ = ('x','y','parent','cost')
        def __init__(self,x,y):
            self.x=float(x);self.y=float(y);self.parent=None;self.cost=0.0

    sx,sy = float(start[0]),float(start[1])
    gx,gy = float(goal[0]), float(goal[1])
    H,W   = grid.shape

    if not _point_free(sx,sy,grid) or not _point_free(gx,gy,grid):
        return None

    root=N(sx,sy); nodes=[root]
    coords=np.empty((max_iter+2,2),dtype=np.float64); coords[0]=[sx,sy]; n=1
    best=None; improve=0; rng=random.Random(seed)

    for it in range(max_iter):
        if best is not None:
            improve += 1
            if improve >= n_improve: break

        if (it%8==0 and best is None) or rng.random()<goal_bias: rx,ry=gx,gy
        else: rx=rng.uniform(0.5,W-1.5); ry=rng.uniform(0.5,H-1.5)

        view=coords[:n]; diffs=view-np.array([rx,ry])
        ni=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2)); near=nodes[ni]

        d=math.hypot(rx-near.x,ry-near.y)
        if d<1e-6: continue
        if d<=eps: nx2,ny2=rx,ry
        else:
            theta=math.atan2(ry-near.y,rx-near.x)
            nx2=near.x+eps*math.cos(theta); ny2=near.y+eps*math.sin(theta)

        if not _point_free(nx2,ny2,grid): continue
        if not _edge_free(near.x,near.y,nx2,ny2,grid): continue

        radius=min(gamma*math.sqrt(math.log(n+1)/(n+1)),eps*4)
        diffs_n=coords[:n]-np.array([nx2,ny2])
        nbr=np.where(np.sqrt(diffs_n[:,0]**2+diffs_n[:,1]**2)<radius)[0]

        new=N(nx2,ny2); bp=near; bc=near.cost+math.hypot(near.x-nx2,near.y-ny2)
        for j in nbr:
            nb=nodes[j]; c=nb.cost+math.hypot(nb.x-nx2,nb.y-ny2)
            if c<bc and _edge_free(nb.x,nb.y,nx2,ny2,grid): bp=nb;bc=c
        new.parent=bp; new.cost=bc; nodes.append(new); coords[n]=[nx2,ny2]; n+=1

        for j in nbr:
            nb=nodes[j]; c2=new.cost+math.hypot(new.x-nb.x,new.y-nb.y)
            if c2<nb.cost and _edge_free(new.x,new.y,nb.x,nb.y,grid):
                nb.parent=new; nb.cost=c2

        dg=math.hypot(nx2-gx,ny2-gy)
        if dg<goal_threshold and _edge_free(nx2,ny2,gx,gy,grid):
            tc=new.cost+dg
            if best is None or tc<best.cost:
                gn=N(gx,gy); gn.parent=new; gn.cost=tc; best=gn

    if best is None: return None
    path=[]; cur=best
    while cur: path.append((cur.x,cur.y)); cur=cur.parent
    return path[::-1]


# ── Start/goal pair generator ─────────────────────────────────────────────────
def _get_pairs(grid, n_pairs, min_dist, margin, map_id):
    H, W = grid.shape
    rng  = random.Random(map_id * 1000)
    free = [(x,y) for y in range(margin, H-margin)
                  for x in range(margin, W-margin)
                  if grid[y, x] == 0]
    if len(free) < 2:
        return []
    pairs = []
    attempts = 0
    while len(pairs) < n_pairs and attempts < 5000:
        attempts += 1
        s = rng.choice(free); g = rng.choice(free)
        if math.hypot(s[0]-g[0], s[1]-g[1]) >= min_dist:
            # Avoid duplicates
            if (s, g) not in pairs:
                pairs.append((s, g))
    return pairs


# ── Worker function (runs in subprocess) ─────────────────────────────────────
def _worker(args):
    map_id, maps_dir, output_dir, pairs_per_map, min_dist, margin = args
    try:
        fpath = os.path.join(maps_dir, f"map_{map_id}.npy")
        if not os.path.exists(fpath):
            return map_id, 0, 0

        grid  = np.load(fpath).astype(np.int8)
        pairs = _get_pairs(grid, pairs_per_map, min_dist, margin, map_id)

        saved = 0; failed = 0
        for pair_idx, (start, goal) in enumerate(pairs):
            seed = map_id * 100 + pair_idx
            path = _rrt_star(start, goal, grid, seed=seed)
            if path is None or not _verify_path(path, grid):
                path = _rrt_star(start, goal, grid, seed=seed+50000,
                                 n_improve=3000)  # retry with more iters
            if path is None or not _verify_path(path, grid):
                failed += 1
                continue

            path = _shortcut(path, grid, attempts=300, seed=seed)

            out_path = os.path.join(output_dir, f"map{map_id:06d}_pair{pair_idx}.pt")
            torch.save({
                "map":   torch.from_numpy(grid),
                "start": torch.tensor(list(start), dtype=torch.float32),
                "goal":  torch.tensor(list(goal),  dtype=torch.float32),
                "path":  torch.tensor(path,         dtype=torch.float32),
            }, out_path)
            saved += 1

        return map_id, saved, failed

    except Exception:
        return map_id, 0, 1


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate RRT* dataset for all maps")
    parser.add_argument("--maps-dir",   default=DEFAULT_MAPS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers",    type=int,
                        default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--num-maps",   type=int, default=172000)
    parser.add_argument("--pairs",      type=int, default=PAIRS_PER_MAP)
    parser.add_argument("--no-resume",  action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Resume: find already-done maps ───────────────────────────────────────
    done_maps = set()
    if not args.no_resume:
        for fname in os.listdir(args.output_dir):
            if fname.endswith(".pt") and fname.startswith("map"):
                try:
                    mid = int(fname.split("_")[0][3:])
                    done_maps.add(mid)
                except: pass

    # A map is "done" if it has PAIRS_PER_MAP files saved
    from collections import Counter
    counts = Counter()
    for fname in os.listdir(args.output_dir):
        if fname.endswith(".pt") and fname.startswith("map"):
            try: counts[int(fname.split("_")[0][3:])] += 1
            except: pass
    done_maps = {mid for mid, cnt in counts.items() if cnt >= args.pairs}

    todo = [i for i in range(args.num_maps) if i not in done_maps]

    print(f"\n{'='*60}")
    print(f"  RRT* Dataset Generator")
    print(f"{'='*60}")
    print(f"  Maps dir    : {args.maps_dir}")
    print(f"  Output dir  : {args.output_dir}")
    print(f"  Total maps  : {args.num_maps:,}")
    print(f"  Done        : {len(done_maps):,}")
    print(f"  Remaining   : {len(todo):,}")
    print(f"  Pairs/map   : {args.pairs}")
    print(f"  Workers     : {args.workers}")
    est_h = len(todo) * args.pairs * 0.040 / 3600 / args.workers
    print(f"  Est. time   : {est_h:.1f} hours")
    print(f"{'='*60}\n")

    if not todo:
        print("Nothing to do — all maps already generated.")
        return

    worker_args = [
        (mid, args.maps_dir, args.output_dir, args.pairs, MIN_DIST, MARGIN)
        for mid in todo
    ]

    t_start    = time.time()
    total_saved  = 0
    total_failed = 0
    done_count   = 0

    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            for map_id, saved, failed in pool.imap_unordered(
                    _worker, worker_args, chunksize=10):
                total_saved  += saved
                total_failed += failed
                done_count   += 1

                if done_count % 500 == 0 or done_count == len(todo):
                    elapsed = time.time() - t_start
                    rate    = done_count / elapsed
                    eta_h   = (len(todo) - done_count) / rate / 3600
                    pct     = done_count / len(todo) * 100
                    print(f"  [{pct:5.1f}%]  {done_count:6,}/{len(todo):,} maps  "
                          f"saved={total_saved:,}  "
                          f"failed={total_failed:,}  "
                          f"eta={eta_h:.2f}h", flush=True)
    else:
        # Single process (Windows fallback)
        for wargs in worker_args:
            map_id, saved, failed = _worker(wargs)
            total_saved  += saved
            total_failed += failed
            done_count   += 1
            if done_count % 1000 == 0:
                elapsed = time.time() - t_start
                rate    = done_count / elapsed
                eta_h   = (len(todo) - done_count) / rate / 3600
                print(f"  {done_count:,}/{len(todo):,}  "
                      f"saved={total_saved:,}  "
                      f"eta={eta_h:.2f}h", flush=True)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Total saved  : {total_saved:,}")
    print(f"  Total failed : {total_failed:,}")
    print(f"  Time elapsed : {elapsed/3600:.2f} hours")
    print(f"  Output dir   : {args.output_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    mp.freeze_support()   # Windows compatibility
    main()
