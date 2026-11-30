# rrt_star_improved.py

import random
import math
import numpy as np


class Node:
    def __init__(self, point):
        self.point = point
        self.parent = None
        self.cost = 0.0


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def collision_free(p, grid):
    x, y = int(math.floor(p[0])), int(math.floor(p[1]))
    if x < 0 or y < 0 or x >= grid.shape[1] or y >= grid.shape[0]:
        return False
    return grid[y][x] == 0


def edge_collision_free(p1, p2, grid, step=0.15):
    dist = distance(p1, p2)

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


def rrt_star(start, goal, grid,
             max_iter=6000,
             eps=5,
             gamma=50,
             goal_bias=0.2,
             goal_threshold=15,
             return_tree=False):

    start = (float(start[0]), float(start[1]))
    goal  = (float(goal[0]),  float(goal[1]))

    nodes = [Node(start)]

    pts = np.array([start])

    best_goal = None

    for i in range(max_iter):

        if random.random() < goal_bias:
            rand = goal
        else:
            rand = (
                random.uniform(0, grid.shape[1]-1),
                random.uniform(0, grid.shape[0]-1)
            )

        diffs = pts - np.array(rand)

        dists = np.sum(diffs**2, axis=1)

        idx = int(np.argmin(dists))

        nearest = nodes[idx]

        new_point = steer(nearest.point, rand, eps)

        if not collision_free(new_point, grid):
            continue

        if not edge_collision_free(nearest.point, new_point, grid):
            continue

        new = Node(new_point)

        new.parent = nearest
        new.cost = nearest.cost + distance(nearest.point, new_point)

        nodes.append(new)

        pts = np.vstack([pts, new_point])

        if distance(new_point, goal) < goal_threshold and \
           edge_collision_free(new_point, goal, grid):

            goal_node = Node(goal)
            goal_node.parent = new
            goal_node.cost = new.cost + distance(new_point, goal)

            best_goal = goal_node

    if best_goal is None:
        if return_tree:
            return None, nodes
        else:
            return None

    path = extract_path(best_goal)

    if return_tree:
        return path, nodes
    else:
        return path


def extract_path(node):

    path = []

    while node:
        path.append(node.point)
        node = node.parent

    return path[::-1]