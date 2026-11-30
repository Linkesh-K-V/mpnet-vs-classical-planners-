# rrt_improved.py
#
# Key fixes vs original:
#   - collision_free uses math.floor (not int/truncation) — correct cell lookup
#   - edge_collision_free uses step=1.0 with floor-based checks — no skipped pixels
#   - steer returns FLOAT — no int() rounding that snaps onto obstacles
#   - extract_path returns FLOAT tuples — no rounding drift at output
#   - numpy vectorized nearest-neighbor — fast, always correct (no stale KDTree)
#   - larger eps + more iterations + higher goal bias for better success rate on dense maps

import random
import math
import numpy as np


# --------------------------------------------------
# Node
# --------------------------------------------------
class Node:
    def __init__(self, point):
        self.point = point      # float tuple (x, y)
        self.parent = None


# --------------------------------------------------
# Distance
# --------------------------------------------------
def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --------------------------------------------------
# Point collision — floor-based cell lookup
# --------------------------------------------------
def collision_free(p, grid):
    x, y = int(math.floor(p[0])), int(math.floor(p[1]))
    if x < 0 or y < 0 or x >= grid.shape[1] or y >= grid.shape[0]:
        return False
    return grid[y][x] == 0


# --------------------------------------------------
# Edge collision — step=1.0 with floor-based checks
# --------------------------------------------------
def edge_collision_free(p1, p2, grid, step=1.0):
    dist = distance(p1, p2)
    if dist < 1e-6:
        return collision_free(p1, grid)
    steps = max(1, int(math.ceil(dist / step)))
    for i in range(steps + 1):
        t = i / steps
        x = p1[0] + (p2[0] - p1[0]) * t
        y = p1[1] + (p2[1] - p1[1]) * t
        if not collision_free((x, y), grid):
            return False
    return True


# --------------------------------------------------
# Steer — pure float, no rounding
# --------------------------------------------------
def steer(from_point, to_point, eps):
    dist = distance(from_point, to_point)
    if dist < eps:
        return to_point
    theta = math.atan2(
        to_point[1] - from_point[1],
        to_point[0] - from_point[0]
    )
    return (
        from_point[0] + eps * math.cos(theta),
        from_point[1] + eps * math.sin(theta)
    )


# --------------------------------------------------
# RRT
# --------------------------------------------------
def rrt(start, goal, grid,
        max_iter=6000,
        eps=5,
        goal_bias=0.15,
        goal_threshold=8):
    """
    Parameters
    ----------
    start          : (x, y)
    goal           : (x, y)
    grid           : 2D np.array, 0=free 1=obstacle
    max_iter       : max iterations
    eps            : step size (pixels) — 5 is standard for 100x100 grids
    goal_bias      : probability of sampling goal directly
    goal_threshold : distance to trigger goal connection

    Returns
    -------
    path : list of float (x, y) tuples, or None
    """
    start = (float(start[0]), float(start[1]))
    goal  = (float(goal[0]),  float(goal[1]))

    if not collision_free(start, grid) or not collision_free(goal, grid):
        return None

    nodes   = [Node(start)]
    pts_arr = np.array([start], dtype=np.float64)   # shape (n, 2) for fast argmin

    for _ in range(max_iter):

        # Sample
        if random.random() < goal_bias:
            rand = goal
        else:
            rand = (
                random.uniform(0, grid.shape[1] - 1),
                random.uniform(0, grid.shape[0] - 1)
            )

        # ✅ Nearest via numpy vectorised distance — always up-to-date
        diffs     = pts_arr - np.array(rand)
        dists_sq  = (diffs[:, 0] ** 2) + (diffs[:, 1] ** 2)
        idx       = int(np.argmin(dists_sq))
        nearest   = nodes[idx]

        new_point = steer(nearest.point, rand, eps)

        if distance(nearest.point, new_point) < 1e-6:
            continue
        if not collision_free(new_point, grid):
            continue
        if not edge_collision_free(nearest.point, new_point, grid):
            continue

        new_node        = Node(new_point)
        new_node.parent = nearest
        nodes.append(new_node)
        pts_arr = np.vstack([pts_arr, new_point])

        # Goal check
        if distance(new_point, goal) < goal_threshold and \
           edge_collision_free(new_point, goal, grid):
            goal_node        = Node(goal)
            goal_node.parent = new_node
            return extract_path(goal_node)

    return None


# --------------------------------------------------
# Extract path — pure floats, no int conversion
# --------------------------------------------------
def extract_path(node):
    path = []
    while node:
        path.append(node.point)
        node = node.parent
    return path[::-1]


# --------------------------------------------------
# Verification (optional)
# --------------------------------------------------
def verify_path(path, grid, label=""):
    collisions = []
    for idx, p in enumerate(path):
        if not collision_free(p, grid):
            collisions.append((idx, p, "point-on-obstacle"))
    for idx in range(len(path) - 1):
        if not edge_collision_free(path[idx], path[idx + 1], grid):
            collisions.append((idx, path[idx], "edge-collision"))
    status = "✅ ZERO" if not collisions else f"❌ {len(collisions)}"
    print(f"  [{label}] {status} collisions  ({len(path)} pts)")
    return collisions