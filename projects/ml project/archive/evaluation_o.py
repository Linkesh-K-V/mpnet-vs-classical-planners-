# evaluation.py

import os
import time
import random
import numpy as np
import matplotlib.pyplot as plt

from astar import astar
from rrt_improved import rrt, collision_free, edge_collision_free
from rrt_star_improved import rrt_star


# --------------------------------------------------
# Config
# --------------------------------------------------
MAPS_DIR     = "data/maps"
NUM_MAPS     = 100
CLEAR_RADIUS = 4
MARGIN       = 5          # min distance from border for random start/goal
RESULTS      = {}


# --------------------------------------------------
# Clear area helper
# --------------------------------------------------
def clear_area(grid, center, radius):
    g = grid.copy()
    cx, cy = int(round(center[0])), int(round(center[1]))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < g.shape[1] and 0 <= ny < g.shape[0]:
                g[ny][nx] = 0
    return g


# --------------------------------------------------
# Random free start/goal — not corners, just any free cell
# --------------------------------------------------
def get_random_free_pair(grid, margin, min_dist=30, seed=None):
    """
    Pick two random free cells at least min_dist apart,
    both at least margin pixels from the border.

    Parameters
    ----------
    grid     : original grid
    margin   : min border distance
    min_dist : min Euclidean distance between start and goal
    seed     : optional seed for reproducibility per map

    Returns
    -------
    (start, goal) or (None, None) if no valid pair found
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
        return None, None

    for _ in range(500):    # 500 attempts
        start = rng.choice(free_cells)
        goal  = rng.choice(free_cells)
        dx    = abs(start[0] - goal[0])
        dy    = abs(start[1] - goal[1])
        dist  = (dx**2 + dy**2) ** 0.5
        if dist >= min_dist:
            return start, goal

    return None, None


# --------------------------------------------------
# Collision check (float-safe)
# --------------------------------------------------
def path_has_collision(path, grid):
    if path is None or len(path) < 2:
        return True
    for p in path:
        if not collision_free(p, grid):
            return True
    for i in range(len(path) - 1):
        if not edge_collision_free(path[i], path[i + 1], grid):
            return True
    return False


# --------------------------------------------------
# Path metrics
# --------------------------------------------------
def path_length(path):
    if path is None or len(path) < 2:
        return 0.0
    pts   = np.array(path, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def path_smoothness(path):
    """Mean squared turning angle — lower = smoother."""
    if path is None or len(path) < 3:
        return 0.0
    pts   = np.array(path, dtype=np.float64)
    total, count = 0.0, 0
    for i in range(1, len(pts) - 1):
        v1 = pts[i - 1] - pts[i]
        v2 = pts[i + 1] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cos_a  = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        total += np.arccos(cos_a) ** 2
        count += 1
    return float(total / count) if count > 0 else 0.0


# --------------------------------------------------
# Evaluate one planner
# --------------------------------------------------
def evaluate(planner_name):

    success, collision_fails = 0, 0
    lengths, times, smooth_vals = [], [], []

    for map_id in range(NUM_MAPS):

        map_path = os.path.join(MAPS_DIR, f"map_{map_id}.npy")
        if not os.path.exists(map_path):
            continue

        grid_orig = np.load(map_path)

        # Random start/goal — same seed per map so all planners get same pair
        start, goal = get_random_free_pair(
            grid_orig, margin=MARGIN, min_dist=30, seed=map_id
        )
        if start is None:
            continue

        # Cleared grid — used for A* and collision validation
        grid_cleared = clear_area(grid_orig, start, CLEAR_RADIUS)
        grid_cleared = clear_area(grid_cleared, goal,  CLEAR_RADIUS)

        t0 = time.perf_counter()

        if planner_name == "A*":
            path = astar(grid_cleared, start, goal)

        elif planner_name == "RRT":
            # rrt/rrt_star clear internally on a copy of grid_orig
            path = rrt(start, goal, grid_orig)

        elif planner_name == "RRT*":
            path = rrt_star(start, goal, grid_orig)

        else:
            raise ValueError(f"Unknown planner: {planner_name}")

        elapsed = time.perf_counter() - t0

        if path is None or len(path) < 2:
            continue

        # Validate on cleared grid (all planners clear start/goal area)
        if path_has_collision(path, grid_cleared):
            collision_fails += 1
            continue

        success     += 1
        lengths.append(path_length(path))
        smooth_vals.append(path_smoothness(path))
        times.append(elapsed)

    return {
        "SuccessRate":    round(success / NUM_MAPS, 4),
        "CollisionFails": collision_fails,
        "AvgLength":      round(float(np.mean(lengths))     if lengths     else 0, 4),
        "AvgTime_s":      round(float(np.mean(times))       if times       else 0, 4),
        "AvgSmooth":      round(float(np.mean(smooth_vals)) if smooth_vals else 0, 4),
    }


# --------------------------------------------------
# Run evaluation
# --------------------------------------------------
planners = ["A*", "RRT", "RRT*"]

for planner in planners:
    print(f"Evaluating {planner} ...")
    RESULTS[planner] = evaluate(planner)

print("\n" + "=" * 55)
print("RESULTS")
print("=" * 55)
for planner, m in RESULTS.items():
    print(f"\n{planner}")
    for k, v in m.items():
        print(f"  {k:<20}: {v}")


# --------------------------------------------------
# Plot
# --------------------------------------------------
metrics_plot = ["SuccessRate", "AvgLength", "AvgTime_s", "AvgSmooth"]
colors       = ["#2196F3", "#FF9800", "#4CAF50"]

fig, axes = plt.subplots(1, 4, figsize=(18, 5))

for ax, metric in zip(axes, metrics_plot):
    vals = [RESULTS[p][metric] for p in planners]
    bars = ax.bar(planners, vals, color=colors, width=0.5, edgecolor="white")
    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_ylabel(metric)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.015,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

plt.suptitle(
    "Planner Comparison — Random start/goal pairs  |  "
    "Expected: RRT* ≥ A* success, shorter than RRT, smoother than A*",
    fontsize=10
)
plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150)
plt.show()
print("\nSaved: evaluation_results.png")