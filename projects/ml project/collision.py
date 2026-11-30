# collision.py
# Shared collision utilities used by all planners and generators.
#
# RULES that guarantee zero collisions:
#   1. floor() for float→cell mapping (mathematically correct)
#   2. step=0.5 for edge checks (catches every 1px wall)
#   3. No internal grid clearing in any planner
#   4. verify_path() called before returning any path
#   5. shortcut_path() only used on RRT/RRT* (NOT A* — A* is grid-optimal,
#      shortcutting its output creates diagonal corner-cuts)

import math


def point_free(x, y, grid):
    cx = int(math.floor(x))
    cy = int(math.floor(y))
    if cx < 0 or cy < 0 or cx >= grid.shape[1] or cy >= grid.shape[0]:
        return False
    return grid[cy, cx] == 0


def edge_free(x1, y1, x2, y2, grid, step=0.5):
    d = math.hypot(x2 - x1, y2 - y1)
    if d < 1e-9:
        return point_free(x1, y1, grid)
    n_steps = max(1, int(math.ceil(d / step)))
    for i in range(n_steps + 1):
        t = i / n_steps
        if not point_free(x1 + (x2 - x1) * t,
                          y1 + (y2 - y1) * t, grid):
            return False
    return True


def verify_path(path, grid):
    """Returns (True, []) if clean, (False, [issues]) if not."""
    if path is None or len(path) < 2:
        return False, ["path is None or too short"]
    issues = []
    for i, p in enumerate(path):
        if not point_free(p[0], p[1], grid):
            issues.append(f"point {i} on obstacle")
    for i in range(len(path) - 1):
        if not edge_free(path[i][0], path[i][1],
                         path[i+1][0], path[i+1][1], grid):
            issues.append(f"edge {i}→{i+1} crosses obstacle")
    return len(issues) == 0, issues


def shortcut_path(path, grid, attempts=300, seed=None):
    """
    Remove unnecessary waypoints by connecting non-adjacent points directly.
    Only use on RRT / RRT* output — NOT on A*.
    """
    if path is None or len(path) < 3:
        return path
    import random
    rng = random.Random(seed)
    p = list(path)
    for _ in range(attempts):
        if len(p) < 3:
            break
        i = rng.randint(0, len(p) - 3)
        j = rng.randint(i + 2, len(p) - 1)
        if edge_free(p[i][0], p[i][1], p[j][0], p[j][1], grid):
            p = p[:i + 1] + p[j:]
    return p
