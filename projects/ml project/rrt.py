# rrt.py — RRT (single tree, fast approximate paths)

import math
import random
import numpy as np
from collision import point_free, edge_free, verify_path, shortcut_path


class _Node:
    __slots__ = ("x", "y", "parent")
    def __init__(self, x, y):
        self.x = float(x); self.y = float(y); self.parent = None


def rrt(start, goal, grid,
        max_iter=5000, eps=5.0, goal_bias=0.15,
        goal_threshold=8.0, shortcut=True,
        shortcut_attempts=300, seed=None):
    H, W = grid.shape
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]),  float(goal[1])

    if not point_free(sx, sy, grid) or not point_free(gx, gy, grid):
        return None

    root = _Node(sx, sy); nodes = [root]
    coords = np.empty((max_iter + 2, 2), dtype=np.float64)
    coords[0] = [sx, sy]; n = 1
    rng = random.Random(seed)

    for iteration in range(max_iter):
        if iteration % 8 == 0 or rng.random() < goal_bias:
            rx, ry = gx, gy
        else:
            rx = rng.uniform(0.5, W - 1.5); ry = rng.uniform(0.5, H - 1.5)

        view  = coords[:n]; diffs = view - np.array([rx, ry])
        near  = nodes[int(np.argmin(diffs[:, 0]**2 + diffs[:, 1]**2))]

        d = math.hypot(rx - near.x, ry - near.y)
        if d < 1e-6: continue
        if d <= eps: nx2, ny2 = rx, ry
        else:
            th = math.atan2(ry - near.y, rx - near.x)
            nx2 = near.x + eps * math.cos(th)
            ny2 = near.y + eps * math.sin(th)

        if not point_free(nx2, ny2, grid): continue
        if not edge_free(near.x, near.y, nx2, ny2, grid): continue

        new = _Node(nx2, ny2); new.parent = near
        nodes.append(new); coords[n] = [nx2, ny2]; n += 1

        if math.hypot(nx2 - gx, ny2 - gy) < goal_threshold:
            if edge_free(nx2, ny2, gx, gy, grid):
                gn = _Node(gx, gy); gn.parent = new
                path = _extract(gn)
                ok, _ = verify_path(path, grid)
                if not ok: continue
                if shortcut:
                    path = shortcut_path(path, grid, shortcut_attempts, seed)
                return path
    return None


def _extract(node):
    path = []
    while node: path.append((node.x, node.y)); node = node.parent
    return path[::-1]
