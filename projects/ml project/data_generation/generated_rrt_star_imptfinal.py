# generate_dataset_rrtstar.py
#
# Uses random start/goal pairs (not corners) — more diverse training data
# All 170k-scale features retained: resume, multiprocessing, timeout, logging

import os
import sys
import time
import json
import random
import argparse
import traceback
import multiprocessing as mp
from multiprocessing import Pool

import numpy as np
import torch

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, total=None, **kw):
            self.iterable = iterable or []; self.total = total or 0; self.n = 0
        def __iter__(self):
            for x in self.iterable:
                yield x; self.n += 1
                if self.n % 500 == 0: print(f"  {self.n}/{self.total}")
        def update(self, n=1): self.n += n
        def set_postfix(self, **kw): pass
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass

from rrt_star_improved import rrt_star, collision_free, edge_collision_free, verify_path


# ============================================================================
# Configuration
# ============================================================================
MAPS_DIR      = "data/maps"
OUTPUT_DIR    = "data/rrt_star/final_samples"
LOG_FILE      = "data/rrt_star/generation_log.jsonl"
STATS_FILE    = "data/rrt_star/generation_stats.json"

MARGIN        = 5     # min pixels from border for start/goal
MIN_DIST      = 30    # min Euclidean distance between start and goal
PAIRS_PER_MAP = 4     # number of random start/goal pairs per map
CLEAR_RADIUS  = 4     # pixels to clear around start/goal

NUM_WORKERS   = max(1, mp.cpu_count() - 1)


# ============================================================================
# Helpers
# ============================================================================

def get_random_free_pairs(grid, margin, min_dist, n_pairs, seed):
    """
    Generate n_pairs random (start, goal) pairs from free cells.
    Uses deterministic seed per map for reproducibility.
    """
    rng  = random.Random(seed)
    h, w = grid.shape

    free_cells = [
        (x, y)
        for y in range(margin, h - margin)
        for x in range(margin, w - margin)
        if grid[y][x] == 0
    ]

    if len(free_cells) < 2:
        return []

    pairs   = []
    attempts = 0

    while len(pairs) < n_pairs and attempts < 1000:
        attempts += 1
        start = rng.choice(free_cells)
        goal  = rng.choice(free_cells)
        dx    = abs(start[0] - goal[0])
        dy    = abs(start[1] - goal[1])
        if (dx**2 + dy**2) ** 0.5 >= min_dist:
            pairs.append((start, goal))

    return pairs


def get_already_done(output_dir):
    done = set()
    if not os.path.exists(output_dir):
        return done
    for fname in os.listdir(output_dir):
        if fname.endswith(".pt") and fname.startswith("sample_map"):
            try:
                mid = int(fname.split("_map")[1].split("_")[0])
                done.add(mid)
            except (IndexError, ValueError):
                pass
    return done


# ============================================================================
# Worker function
# ============================================================================

def process_map(args):
    map_id, map_file, maps_dir, output_dir, margin, min_dist, pairs_per_map, clear_radius = args

    result = {
        "map_id":  map_id,
        "saved":   0,
        "failed":  0,
        "skipped": 0,
        "error":   None,
        "time_s":  0.0,
    }

    t0 = time.time()

    try:
        grid_orig = np.load(os.path.join(maps_dir, map_file))

        pairs = get_random_free_pairs(
            grid_orig, margin, min_dist, pairs_per_map, seed=map_id
        )

        if not pairs:
            result["skipped"] = 1
            result["error"]   = "no_free_pairs"
            return result

        for pair_id, (start, goal) in enumerate(pairs):

            out_path = os.path.join(output_dir, f"sample_map{map_id}_{pair_id}.pt")
            if os.path.exists(out_path):
                result["saved"] += 1
                continue

            # rrt_star copies grid internally and clears start/goal area
            path = rrt_star(
                start, goal, grid_orig,
                clear_radius=clear_radius
            )

            if path is None or len(path) < 2:
                result["failed"] += 1
                continue

            # Build cleared grid for verification
            g = grid_orig.copy()
            cx, cy = int(round(start[0])), int(round(start[1]))
            gx, gy = int(round(goal[0])),  int(round(goal[1]))
            for dy in range(-clear_radius, clear_radius + 1):
                for dx in range(-clear_radius, clear_radius + 1):
                    for nx, ny in [(cx+dx, cy+dy), (gx+dx, gy+dy)]:
                        if 0 <= nx < g.shape[1] and 0 <= ny < g.shape[0]:
                            g[ny][nx] = 0

            collisions = verify_path(path, g)
            if collisions:
                result["failed"] += 1
                continue

            sample = {
                "map":   torch.tensor(g,     dtype=torch.float32),
                "start": torch.tensor(start, dtype=torch.float32),
                "goal":  torch.tensor(goal,  dtype=torch.float32),
                "path":  torch.tensor(path,  dtype=torch.float32),
            }

            torch.save(sample, out_path)
            result["saved"] += 1

    except Exception:
        result["error"] = traceback.format_exc(limit=3)

    result["time_s"] = round(time.time() - t0, 2)
    return result


# ============================================================================
# Main
# ============================================================================

def main(num_workers, resume):

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    map_files  = sorted([f for f in os.listdir(MAPS_DIR) if f.endswith(".npy")])
    total_maps = len(map_files)

    if total_maps == 0:
        print(f"[!] No .npy files found in {MAPS_DIR}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Total maps       : {total_maps:,}")
    print(f"  Pairs per map    : {PAIRS_PER_MAP}  (random, not corners)")
    print(f"  Min pair dist    : {MIN_DIST}px")
    print(f"  Workers          : {num_workers}")
    print(f"  Resume           : {resume}")
    print(f"{'='*60}\n")

    done_ids = get_already_done(OUTPUT_DIR) if resume else set()
    if done_ids:
        print(f"  Resume: {len(done_ids):,} maps already done, skipping.")

    work_queue = [
        (map_id, mf, MAPS_DIR, OUTPUT_DIR,
         MARGIN, MIN_DIST, PAIRS_PER_MAP, CLEAR_RADIUS)
        for map_id, mf in enumerate(map_files)
        if map_id not in done_ids
    ]

    remaining = len(work_queue)
    print(f"  Maps to process  : {remaining:,}\n")

    if remaining == 0:
        print("Nothing to do.")
        return

    total_saved = total_failed = total_skipped = total_errors = 0
    run_start   = time.time()
    log_fh      = open(LOG_FILE, "a", buffering=1)

    with Pool(processes=num_workers) as pool:
        jobs = pool.imap_unordered(process_map, work_queue, chunksize=1)

        with tqdm(total=remaining, desc="Generating", unit="map",
                  dynamic_ncols=True) as pbar:
            for res in jobs:
                total_saved   += res["saved"]
                total_failed  += res["failed"]
                total_skipped += res["skipped"]
                if res["error"] and "no_free_pairs" not in str(res["error"]):
                    total_errors += 1
                pbar.update(1)
                pbar.set_postfix(
                    saved=total_saved,
                    failed=total_failed,
                    err=total_errors
                )
                log_fh.write(json.dumps(res) + "\n")

    log_fh.close()

    elapsed   = time.time() - run_start
    hrs, rem  = divmod(elapsed, 3600)
    mins, sec = divmod(rem, 60)

    stats = {
        "total_maps":      total_maps,
        "maps_processed":  remaining,
        "pairs_per_map":   PAIRS_PER_MAP,
        "total_saved":     total_saved,
        "total_failed":    total_failed,
        "total_skipped":   total_skipped,
        "total_errors":    total_errors,
        "elapsed_s":       round(elapsed, 1),
        "samples_per_sec": round(total_saved / max(elapsed, 1), 2),
    }

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Samples saved    : {total_saved:,}")
    print(f"  RRT* failed      : {total_failed:,}")
    print(f"  Maps skipped     : {total_skipped:,}")
    print(f"  Errors           : {total_errors:,}")
    print(f"  Time             : {int(hrs)}h {int(mins)}m {int(sec)}s")
    print(f"  Throughput       : {stats['samples_per_sec']} samples/sec")
    print(f"{'='*60}\n")


# ============================================================================
# Entry point
# ============================================================================

if __name__ == "__main__":
    mp.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",    type=int, default=NUM_WORKERS)
    parser.add_argument("--no-resume",  action="store_true")
    parser.add_argument("--maps-dir",   type=str, default=MAPS_DIR)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--pairs",      type=int, default=PAIRS_PER_MAP,
                        help="Random start/goal pairs per map (default: 4)")
    args = parser.parse_args()

    MAPS_DIR      = args.maps_dir
    OUTPUT_DIR    = args.output_dir
    PAIRS_PER_MAP = args.pairs
    LOG_FILE      = os.path.join(os.path.dirname(OUTPUT_DIR), "generation_log.jsonl")
    STATS_FILE    = os.path.join(os.path.dirname(OUTPUT_DIR), "generation_stats.json")

    main(num_workers=args.workers, resume=not args.no_resume)