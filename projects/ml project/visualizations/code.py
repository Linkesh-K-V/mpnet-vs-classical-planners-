# visualize_paths.py
#
# Visualizes A*, RRT, RRT* paths on 6 different map types:
#   1. Random sparse   — 10% obstacles (easy)
#   2. Random dense    — 30% obstacles (hard)
#   3. Maze-like       — corridor walls
#   4. Room with door  — single narrow passage
#   5. Open field      — almost no obstacles
#   6. Real map        — loaded from data/maps/ (your actual training map)

import os
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from astar      import astar
from rrt      import rrt,      point_free, edge_free
from rrt_star import rrt_star


# ============================================================================
# Map generators
# ============================================================================

def make_random_sparse(size=100, seed=1):
    rng  = np.random.default_rng(seed)
    grid = (rng.random((size, size)) < 0.10).astype(np.int8)
    _free_borders(grid)
    return grid, "Random Sparse (10% obstacles)"


def make_random_dense(size=100, seed=2):
    rng  = np.random.default_rng(seed)
    grid = (rng.random((size, size)) < 0.30).astype(np.int8)
    _free_borders(grid)
    return grid, "Random Dense (30% obstacles)"


def make_maze(size=100, seed=3):
    """Horizontal and vertical walls with gaps."""
    rng  = random.Random(seed)
    grid = np.zeros((size, size), dtype=np.int8)

    # Horizontal walls every ~12 rows
    for row in range(12, size - 12, 12):
        grid[row, :] = 1
        # Cut 2 random gaps per wall
        for _ in range(2):
            gap = rng.randint(2, size - 12)
            grid[row, gap:gap+8] = 0

    # Vertical walls every ~20 cols
    for col in range(20, size - 20, 20):
        grid[:, col] = 1
        for _ in range(2):
            gap = rng.randint(2, size - 12)
            grid[gap:gap+8, col] = 0

    _free_borders(grid)
    _free_corners(grid, 6)
    return grid, "Maze-like (walls with gaps)"


def make_room_with_door(size=100):
    """One big room dividing wall with a single narrow door."""
    grid = np.zeros((size, size), dtype=np.int8)
    mid  = size // 2

    # Vertical wall in the middle
    grid[:, mid] = 1

    # One narrow door (5px wide)
    door_y = size // 2 - 2
    grid[door_y:door_y+5, mid] = 0

    _free_borders(grid)
    _free_corners(grid, 6)
    return grid, "Room with Single Door"


def make_open_field(size=100, seed=5):
    """Sparse scattered pillars."""
    rng  = np.random.default_rng(seed)
    grid = np.zeros((size, size), dtype=np.int8)

    # Place ~30 small obstacle blocks
    for _ in range(30):
        r = rng.integers(5, size - 10)
        c = rng.integers(5, size - 10)
        h = rng.integers(2, 6)
        w = rng.integers(2, 6)
        grid[r:r+h, c:c+w] = 1

    _free_borders(grid)
    _free_corners(grid, 6)
    return grid, "Open Field (scattered pillars)"


def make_cluttered(size=100, seed=6):
    """Many small random obstacles clustered in center."""
    rng  = np.random.default_rng(seed)
    grid = np.zeros((size, size), dtype=np.int8)

    for _ in range(80):
        r = rng.integers(20, size - 20)
        c = rng.integers(20, size - 20)
        h = rng.integers(1, 5)
        w = rng.integers(1, 5)
        grid[r:r+h, c:c+w] = 1

    _free_borders(grid)
    _free_corners(grid, 6)
    return grid, "Cluttered Center"


def load_real_map(maps_dir="data/maps", map_id=0):
    fpath = os.path.join(maps_dir, f"map_{map_id}.npy")
    if os.path.exists(fpath):
        grid = np.load(fpath)
        return grid.astype(np.int8), f"Real Map (map_{map_id}.npy)"
    # Fallback if no maps directory
    return make_random_sparse(seed=99)[0], "Fallback Random Map"


# ============================================================================
# Border / corner helpers
# ============================================================================
def _free_borders(grid):
    grid[0, :]  = 0
    grid[-1, :] = 0
    grid[:, 0]  = 0
    grid[:, -1] = 0


def _free_corners(grid, radius=6):
    s = grid.shape
    grid[0:radius,        0:radius]        = 0
    grid[0:radius,        -radius:]        = 0
    grid[-radius:,        0:radius]        = 0
    grid[-radius:,        -radius:]        = 0


# ============================================================================
# Pick start / goal — guaranteed free, far apart
# ============================================================================
def pick_start_goal(grid, margin=8, min_dist=50, seed=42):
    H, W = grid.shape
    rng  = random.Random(seed)
    free = [
        (x, y)
        for y in range(margin, H - margin)
        for x in range(margin, W - margin)
        if grid[y, x] == 0
    ]
    if len(free) < 2:
        return (margin, margin), (W-margin-1, H-margin-1)
    for _ in range(2000):
        s = rng.choice(free)
        g = rng.choice(free)
        if math.hypot(s[0]-g[0], s[1]-g[1]) >= min_dist:
            return s, g
    return free[0], free[-1]


# ============================================================================
# Draw one map+paths panel
# ============================================================================
PLANNER_COLORS = {
    "A*":   "#2196F3",   # blue
    "RRT":  "#FF9800",   # orange
    "RRT*": "#4CAF50",   # green
}


def draw_panel(ax, grid, start, goal, paths, title):
    H, W = grid.shape

    # Background: white=free, dark=obstacle
    cmap = ListedColormap(["#F5F5F5", "#2C2C2C"])
    ax.imshow(grid, cmap=cmap, origin="upper",
              extent=[0, W, H, 0], aspect="equal")

    # Draw paths
    for name, path in paths.items():
        if path is None:
            continue
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(xs, ys,
                color=PLANNER_COLORS[name],
                linewidth=2.0,
                alpha=0.85,
                zorder=3,
                label=f"{name} ({len(path)} pts)")

    # Start and goal markers
    ax.scatter(*start, color="#00E676", s=120, zorder=5,
               marker="o", edgecolors="white", linewidths=1.5)
    ax.scatter(*goal,  color="#FF1744", s=120, zorder=5,
               marker="*", edgecolors="white", linewidths=1.5)

    ax.text(start[0]+1, start[1]-2, "S", color="#00E676",
            fontsize=8, fontweight="bold", zorder=6)
    ax.text(goal[0]+1,  goal[1]-2,  "G", color="#FF1744",
            fontsize=8, fontweight="bold", zorder=6)

    ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # Mini legend inside panel
    ax.legend(loc="lower right", fontsize=6.5,
              framealpha=0.85, edgecolor="gray",
              handlelength=1.5, labelspacing=0.3)


# ============================================================================
# Run all planners on one map
# ============================================================================
def run_planners(grid, start, goal):
    paths = {}

    paths["A*"] = astar(grid, start, goal)

    paths["RRT"] = rrt(start, goal, grid)

    paths["RRT*"] = rrt_star(start, goal, grid)

    return paths


# ============================================================================
# Main
# ============================================================================
def main():
    # All map types
    maps = [
        make_random_sparse(),
        make_random_dense(),
        make_maze(),
        make_room_with_door(),
        make_open_field(),
        make_cluttered(),
        load_real_map("data/maps", map_id=0),
        load_real_map("data/maps", map_id=100),
        load_real_map("data/maps", map_id=500),
    ]

    n_maps = len(maps)
    cols   = 3
    rows   = math.ceil(n_maps / cols)

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 6, rows * 6))
    axes = axes.flatten()

    for i, (grid, map_title) in enumerate(maps):
        start, goal = pick_start_goal(grid, margin=8, min_dist=40, seed=42+i)
        paths       = run_planners(grid, start, goal)

        # Print stats to terminal
        print(f"\n{'─'*50}")
        print(f"  {map_title}")
        print(f"  Start={start}  Goal={goal}")
        for name, path in paths.items():
            if path is None:
                print(f"  {name:<6}: ✗ No path found")
            else:
                length = sum(
                    math.hypot(path[j][0]-path[j-1][0],
                               path[j][1]-path[j-1][1])
                    for j in range(1, len(path))
                )
                print(f"  {name:<6}: ✓  pts={len(path):4d}  "
                      f"length={length:6.1f}px")

        draw_panel(axes[i], grid, start, goal, paths, map_title)

    # Hide unused subplots
    for j in range(n_maps, len(axes)):
        axes[j].axis("off")

    # Global legend at the bottom
    patches = [
        mpatches.Patch(color="#2C2C2C", label="Obstacle"),
        mpatches.Patch(color="#F5F5F5", label="Free space"),
        mpatches.Patch(color="#00E676", label="Start (S)"),
        mpatches.Patch(color="#FF1744", label="Goal (G)"),
        mpatches.Patch(color=PLANNER_COLORS["A*"],   label="A* path"),
        mpatches.Patch(color=PLANNER_COLORS["RRT"],  label="RRT path"),
        mpatches.Patch(color=PLANNER_COLORS["RRT*"], label="RRT* path"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=7,
               fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("Path Planning Comparison — A* vs RRT vs RRT*\n"
                 "on Different Map Types",
                 fontsize=14, fontweight="bold", y=1.01)

    plt.tight_layout(pad=1.5)
    plt.savefig("path_visualization.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\n\nSaved: path_visualization.png")


if __name__ == "__main__":
    main()