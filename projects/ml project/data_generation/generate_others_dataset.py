# generate_others_dataset.py
#
# Generates path data for RRT and A* on 20 sample maps, 4 paths each.
# This is NOT for MPNet training — it's for comparison/analysis only.
#
# RRT* is the chosen algorithm for MPNet training.
# See generate_rrtstar_dataset.py for the full 172k map run.

import os
import math
import random
import numpy as np
import torch

from astar    import astar
from rrt      import rrt
from collision import verify_path

# ── Config ────────────────────────────────────────────────────────────────────
MAPS_DIR      = "data/maps"
OUTPUT_DIR    = "data/others"
NUM_MAPS      = 20
PAIRS_PER_MAP = 4
MIN_DIST      = 30
MARGIN        = 8
SEED          = 42


# ── Start/goal pairs ──────────────────────────────────────────────────────────
def get_pairs(grid, n_pairs, min_dist, margin, map_id):
    H, W = grid.shape
    rng  = random.Random(map_id * 1000 + SEED)
    free = [(x,y) for y in range(margin, H-margin)
                  for x in range(margin, W-margin)
                  if grid[y,x] == 0]
    if len(free) < 2: return []
    pairs = []; attempts = 0
    while len(pairs) < n_pairs and attempts < 5000:
        attempts += 1
        s = rng.choice(free); g = rng.choice(free)
        if math.hypot(s[0]-g[0], s[1]-g[1]) >= min_dist:
            if (s, g) not in pairs:
                pairs.append((s, g))
    return pairs


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    for algo in ["rrt", "astar"]:
        out = os.path.join(OUTPUT_DIR, algo)
        os.makedirs(out, exist_ok=True)

    total_saved = {"rrt": 0, "astar": 0}
    total_col   = {"rrt": 0, "astar": 0}

    print(f"\n{'='*55}")
    print(f"  Generating RRT + A* paths on {NUM_MAPS} maps")
    print(f"  {PAIRS_PER_MAP} pairs per map")
    print(f"{'='*55}\n")

    for map_id in range(NUM_MAPS):
        fpath = os.path.join(MAPS_DIR, f"map_{map_id}.npy")
        if not os.path.exists(fpath):
            print(f"  [!] map_{map_id}.npy not found — skipping")
            continue

        grid  = np.load(fpath).astype(np.int8)
        pairs = get_pairs(grid, PAIRS_PER_MAP, MIN_DIST, MARGIN, map_id)

        print(f"  map_{map_id}  ({len(pairs)} pairs):")

        for pair_idx, (start, goal) in enumerate(pairs):
            seed = map_id * 100 + pair_idx

            # ── RRT ──────────────────────────────────────────────────────────
            rrt_path = rrt(start, goal, grid, seed=seed)
            ok, _    = verify_path(rrt_path, grid)
            if ok:
                torch.save({
                    "map":   torch.from_numpy(grid),
                    "start": torch.tensor(list(start), dtype=torch.float32),
                    "goal":  torch.tensor(list(goal),  dtype=torch.float32),
                    "path":  torch.tensor(rrt_path,    dtype=torch.float32),
                }, os.path.join(OUTPUT_DIR, "rrt",
                               f"map{map_id:04d}_pair{pair_idx}.pt"))
                total_saved["rrt"] += 1
                L = sum(math.hypot(rrt_path[k][0]-rrt_path[k-1][0],
                                   rrt_path[k][1]-rrt_path[k-1][1])
                        for k in range(1, len(rrt_path)))
                print(f"    pair{pair_idx} RRT:  ✓  pts={len(rrt_path):3d}  "
                      f"len={L:6.1f}px")
            else:
                total_col["rrt"] += 1
                print(f"    pair{pair_idx} RRT:  ✗ failed")

            # ── A* ───────────────────────────────────────────────────────────
            astar_path = astar(grid, start, goal)
            ok, _      = verify_path(astar_path, grid)
            if ok:
                torch.save({
                    "map":   torch.from_numpy(grid),
                    "start": torch.tensor(list(start), dtype=torch.float32),
                    "goal":  torch.tensor(list(goal),  dtype=torch.float32),
                    "path":  torch.tensor(astar_path,  dtype=torch.float32),
                }, os.path.join(OUTPUT_DIR, "astar",
                               f"map{map_id:04d}_pair{pair_idx}.pt"))
                total_saved["astar"] += 1
                L = sum(math.hypot(astar_path[k][0]-astar_path[k-1][0],
                                   astar_path[k][1]-astar_path[k-1][1])
                        for k in range(1, len(astar_path)))
                print(f"    pair{pair_idx} A*:   ✓  pts={len(astar_path):3d}  "
                      f"len={L:6.1f}px")
            else:
                total_col["astar"] += 1
                print(f"    pair{pair_idx} A*:   ✗ failed")

    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  RRT   saved={total_saved['rrt']}  "
          f"failed={total_col['rrt']}")
    print(f"  A*    saved={total_saved['astar']}  "
          f"failed={total_col['astar']}")
    print(f"\n  Output: {OUTPUT_DIR}/rrt/  and  {OUTPUT_DIR}/astar/")
    print(f"\n  NOTE: These files are for comparison only.")
    print(f"  MPNet training uses: data/rrt_star/  (full 172k maps)")


if __name__ == "__main__":
    main()
