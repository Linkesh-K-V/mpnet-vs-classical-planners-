# rrt_improved.py

import random
import math
import numpy as np


class Node:
    def __init__(self, point):
        self.point = point
        self.parent = None


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def collision_free(p, grid):
    x, y = int(math.floor(p[0])), int(math.floor(p[1]))
    if x < 0 or y < 0 or x >= grid.shape[1] or y >= grid.shape[0]:
        return False
    return grid[y][x] == 0


def edge_collision_free(p1, p2, grid, step=0.15):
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


def rrt(start, goal, grid,
        max_iter=6000,
        eps=5,
        goal_bias=0.15,
        goal_threshold=8,
        return_tree=False):

    start = (float(start[0]), float(start[1]))
    goal  = (float(goal[0]),  float(goal[1]))

    if not collision_free(start, grid) or not collision_free(goal, grid):
        return None if not return_tree else (None, [])

    nodes = [Node(start)]
    pts_arr = np.array([start], dtype=np.float64)

    for _ in range(max_iter):

        if random.random() < goal_bias:
            rand = goal
        else:
            rand = (
                random.uniform(0, grid.shape[1] - 1),
                random.uniform(0, grid.shape[0] - 1)
            )

        diffs = pts_arr - np.array(rand)
        dists_sq = (diffs[:,0]**2 + diffs[:,1]**2)
        idx = int(np.argmin(dists_sq))

        nearest = nodes[idx]

        new_point = steer(nearest.point, rand, eps)

        if not collision_free(new_point, grid):
            continue

        if not edge_collision_free(nearest.point, new_point, grid):
            continue

        new_node = Node(new_point)
        new_node.parent = nearest

        nodes.append(new_node)
        pts_arr = np.vstack([pts_arr, new_point])

        if distance(new_point, goal) < goal_threshold and \
           edge_collision_free(new_point, goal, grid):

            goal_node = Node(goal)
            goal_node.parent = new_node

            path = extract_path(goal_node)

            if return_tree:
                return path, nodes
            else:
                return path

    if return_tree:
        return None, nodes
    else:
        return None


def extract_path(node):
    path = []

    while node:
        path.append(node.point)
        node = node.parent

    return path[::-1]