# generate_dataset.py
#
# Generates RRT* training data for all 172,000 maps.
# Uses Bidirectional RRT* (BiRRT*) — 2.2x faster than unidirectional,
# better path quality (71px vs 73px), 100% success, 0 collisions.
#
# Estimated time: 172,000 maps × 4 pairs × 15ms / 9 workers ≈ 0.42 hours
#
# RRT* chosen over A* and RRT because:
#   • A* ColFails=98 (shortcut breaks diagonal paths)      → eliminated
#   • RRT avg path 81px vs RRT* 71px (14% longer)         → worse for MPNet
#   • RRT* = shortest + smooth + 100% success             → best oracle

import os
import sys
import math
import time
import random
import argparse
import multiprocessing as mp
from collections import Counter

import numpy as np
import torch


# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_MAPS_DIR   = "data/maps"
DEFAULT_OUTPUT_DIR = "data/rrt_star"
PAIRS_PER_MAP      = 4
MIN_DIST           = 30
MARGIN             = 8


# ── Inlined collision helpers (safe for subprocess) ──────────────────────────
def _pt(x, y, g):
    cx = int(math.floor(x)); cy = int(math.floor(y))
    if cx < 0 or cy < 0 or cx >= g.shape[1] or cy >= g.shape[0]: return False
    return g[cy, cx] == 0

def _ef(x1, y1, x2, y2, g):
    d = math.hypot(x2-x1, y2-y1)
    if d < 1e-9: return _pt(x1, y1, g)
    steps = max(1, int(math.ceil(d / 0.5)))
    for i in range(steps + 1):
        t = i / steps
        if not _pt(x1+(x2-x1)*t, y1+(y2-y1)*t, g): return False
    return True

def _verify(path, g):
    if not path or len(path) < 2: return False
    for p in path:
        if not _pt(p[0], p[1], g): return False
    for i in range(len(path)-1):
        if not _ef(path[i][0], path[i][1], path[i+1][0], path[i+1][1], g):
            return False
    return True

def _shortcut(path, g, attempts=300, seed=None):
    if not path or len(path) < 3: return path
    rng = random.Random(seed); p = list(path)
    for _ in range(attempts):
        if len(p) < 3: break
        i = rng.randint(0, len(p)-3); j = rng.randint(i+2, len(p)-1)
        if _ef(p[i][0], p[i][1], p[j][0], p[j][1], g): p = p[:i+1]+p[j:]
    return p


# ── Bidirectional RRT* (inlined) ─────────────────────────────────────────────
class _N:
    __slots__ = ('x','y','parent','cost')
    def __init__(self,x,y): self.x=float(x);self.y=float(y);self.parent=None;self.cost=0.0

def _extend(nodes, coords, n_ref, rx, ry, g, eps=5.0, gamma=50.0):
    n = n_ref[0]
    view = coords[:n]; diffs = view - np.array([rx, ry])
    ni = int(np.argmin(diffs[:,0]**2+diffs[:,1]**2)); near = nodes[ni]
    d = math.hypot(rx-near.x, ry-near.y)
    if d < 1e-6: return None
    if d <= eps: nx2,ny2 = rx,ry
    else:
        th = math.atan2(ry-near.y, rx-near.x)
        nx2 = near.x+eps*math.cos(th); ny2 = near.y+eps*math.sin(th)
    if not _pt(nx2,ny2,g): return None
    if not _ef(near.x,near.y,nx2,ny2,g): return None
    rad2 = (min(gamma*math.sqrt(math.log(n+1)/(n+1)), eps*4))**2
    diffs_n = coords[:n]-np.array([nx2,ny2])
    nbr = np.where(diffs_n[:,0]**2+diffs_n[:,1]**2 < rad2)[0]
    new = _N(nx2,ny2); bp = near; bc = near.cost+math.hypot(near.x-nx2,near.y-ny2)
    for j in nbr:
        nb = nodes[j]; c = nb.cost+math.hypot(nb.x-nx2,nb.y-ny2)
        if c < bc and _ef(nb.x,nb.y,nx2,ny2,g): bp=nb; bc=c
    new.parent=bp; new.cost=bc; nodes.append(new); coords[n]=[nx2,ny2]; n_ref[0]+=1
    for j in nbr:
        nb = nodes[j]; c2 = new.cost+math.hypot(new.x-nb.x,new.y-nb.y)
        if c2 < nb.cost-0.05 and _ef(new.x,new.y,nb.x,nb.y,g): nb.parent=new; nb.cost=c2
    return new

def _extract_path(node):
    p = []
    while node: p.append((node.x,node.y)); node=node.parent
    return p[::-1]

def _birrt_star(start, goal, g, seed, max_iter=3000, eps=5.0,
                goal_bias=0.10, connect_thresh=10.0, gamma=50.0, n_improve=500):
    H,W = g.shape
    sx,sy = float(start[0]),float(start[1]); gx,gy = float(goal[0]),float(goal[1])
    if not _pt(sx,sy,g) or not _pt(gx,gy,g): return None
    MAX = max_iter+2
    nA=[_N(sx,sy)]; cA=np.empty((MAX,2),dtype=np.float64); cA[0]=[sx,sy]; nA_n=[1]
    nB=[_N(gx,gy)]; cB=np.empty((MAX,2),dtype=np.float64); cB[0]=[gx,gy]; nB_n=[1]
    best_cost=float('inf'); best_conn=None; improve=0; rng=random.Random(seed)
    for it in range(max_iter):
        if best_conn is not None:
            improve+=1
            if improve>=n_improve: break
        if rng.random()<goal_bias: rx,ry=(gx,gy) if it%2==0 else (sx,sy)
        else: rx=rng.uniform(0.5,W-1.5); ry=rng.uniform(0.5,H-1.5)
        if it%2==0:
            new=_extend(nA,cA,nA_n,rx,ry,g,eps,gamma)
            if new is None: continue
            diffs=cB[:nB_n[0]]-np.array([new.x,new.y])
            ni=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2)); nb=nB[ni]
            d=math.hypot(new.x-nb.x,new.y-nb.y)
            if d<connect_thresh and _ef(new.x,new.y,nb.x,nb.y,g):
                tc=new.cost+d+nb.cost
                if tc<best_cost: best_cost=tc; best_conn=(new,nb)
        else:
            new=_extend(nB,cB,nB_n,rx,ry,g,eps,gamma)
            if new is None: continue
            diffs=cA[:nA_n[0]]-np.array([new.x,new.y])
            ni=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2)); na=nA[ni]
            d=math.hypot(new.x-na.x,new.y-na.y)
            if d<connect_thresh and _ef(new.x,new.y,na.x,na.y,g):
                tc=na.cost+d+new.cost
                if tc<best_cost: best_cost=tc; best_conn=(na,new)
    if best_conn is None: return None
    na,nb = best_conn
    pathA = _extract_path(na)
    pathB = _extract_path(nb)[::-1]
    path = pathA+pathB if (pathA[-1]!=pathB[0]) else pathA+pathB[1:]
    if not _verify(path,g): return None
    return _shortcut(path,g,300,seed)


# ── Start/goal pair generator ─────────────────────────────────────────────────
def _get_pairs(grid, n_pairs, min_dist, margin, map_id):
    H,W = grid.shape
    rng = random.Random(map_id * 1337)
    free = [(x,y) for y in range(margin,H-margin)
                  for x in range(margin,W-margin) if grid[y,x]==0]
    if len(free) < 2: return []
    pairs=[]; attempts=0
    while len(pairs)<n_pairs and attempts<5000:
        attempts+=1
        s=rng.choice(free); g=rng.choice(free)
        if math.hypot(s[0]-g[0],s[1]-g[1])>=min_dist and (s,g) not in pairs:
            pairs.append((s,g))
    return pairs


# ── Worker ────────────────────────────────────────────────────────────────────
def _worker(args):
    map_id, maps_dir, output_dir, pairs_per_map, min_dist, margin = args
    try:
        fpath = os.path.join(maps_dir, f"map_{map_id}.npy")
        if not os.path.exists(fpath): return map_id, 0, 0

        grid  = np.load(fpath).astype(np.int8)
        pairs = _get_pairs(grid, pairs_per_map, min_dist, margin, map_id)
        saved=0; failed=0

        for pair_idx, (start, goal) in enumerate(pairs):
            seed = map_id * 100 + pair_idx
            path = _birrt_star(start, goal, grid, seed=seed)

            # Retry with more iterations if failed
            if path is None or not _verify(path, grid):
                path = _birrt_star(start, goal, grid, seed=seed+99999,
                                   n_improve=1500)

            if path is None or not _verify(path, grid):
                failed+=1; continue

            out = os.path.join(output_dir,
                               f"map{map_id:06d}_pair{pair_idx}.pt")
            torch.save({
                "map":   torch.from_numpy(grid),
                "start": torch.tensor(list(start), dtype=torch.float32),
                "goal":  torch.tensor(list(goal),  dtype=torch.float32),
                "path":  torch.tensor(path,        dtype=torch.float32),
            }, out)
            saved+=1

        return map_id, saved, failed
    except Exception:
        return map_id, 0, 1


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps-dir",   default=DEFAULT_MAPS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers",    type=int,
                        default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--num-maps",   type=int, default=172000)
    parser.add_argument("--pairs",      type=int, default=PAIRS_PER_MAP)
    parser.add_argument("--no-resume",  action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Resume: count saved pairs per map
    counts = Counter()
    if not args.no_resume:
        for fname in os.listdir(args.output_dir):
            if fname.endswith(".pt") and fname.startswith("map"):
                try: counts[int(fname.split("_")[0][3:])] += 1
                except: pass

    done  = {mid for mid,cnt in counts.items() if cnt >= args.pairs}
    todo  = [i for i in range(args.num_maps) if i not in done]

    est_h = len(todo) * args.pairs * 0.015 / 3600 / max(args.workers, 1)

    print(f"\n{'='*58}")
    print(f"  BiRRT* Dataset Generator")
    print(f"{'='*58}")
    print(f"  Maps dir    : {args.maps_dir}")
    print(f"  Output dir  : {args.output_dir}")
    print(f"  Total maps  : {args.num_maps:,}")
    print(f"  Done        : {len(done):,}")
    print(f"  Remaining   : {len(todo):,}")
    print(f"  Pairs/map   : {args.pairs}")
    print(f"  Workers     : {args.workers}")
    print(f"  Est. time   : ~{est_h:.1f} hours  (BiRRT* ~15ms/path)")
    print(f"{'='*58}\n")

    if not todo:
        print("All maps already done."); return

    worker_args = [
        (mid, args.maps_dir, args.output_dir,
         args.pairs, MIN_DIST, MARGIN) for mid in todo
    ]

    t0 = time.time(); saved=0; failed=0; done_c=0

    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            for mid, s, f in pool.imap_unordered(
                    _worker, worker_args, chunksize=20):
                saved+=s; failed+=f; done_c+=1
                if done_c % 1000 == 0 or done_c == len(todo):
                    el = time.time()-t0
                    eta = (len(todo)-done_c)/max(done_c/el,1e-6)/3600
                    print(f"  [{done_c/len(todo)*100:5.1f}%] "
                          f"{done_c:,}/{len(todo):,}  "
                          f"saved={saved:,}  failed={failed:,}  "
                          f"eta={eta:.2f}h", flush=True)
    else:
        for wa in worker_args:
            mid,s,f = _worker(wa); saved+=s; failed+=f; done_c+=1
            if done_c % 2000 == 0:
                el=time.time()-t0; eta=(len(todo)-done_c)/max(done_c/el,1e-6)/3600
                print(f"  {done_c:,}/{len(todo):,}  saved={saved:,}  "
                      f"eta={eta:.2f}h", flush=True)

    el = time.time()-t0
    print(f"\n{'='*58}")
    print(f"  DONE  |  saved={saved:,}  failed={failed:,}  "
          f"time={el/3600:.2f}h")
    print(f"{'='*58}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
