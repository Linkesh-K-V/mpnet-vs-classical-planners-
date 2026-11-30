# improved_astar.py
import heapq
import math
import numpy as np


def heuristic(a, b):
    # Euclidean distance (better for diagonal)
    return math.hypot(a[0] - b[0], a[1] - b[1])


def astar(grid, start, goal):

    rows, cols = grid.shape

    # 8-direction motion model
    motions = [
        (-1, 0, 1),
        (1, 0, 1),
        (0, -1, 1),
        (0, 1, 1),
        (-1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (1, 1, math.sqrt(2)),
    ]

    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_cost = {start: 0}

    visited = set()

    while open_set:

        _, current = heapq.heappop(open_set)

        if current in visited:
            continue

        visited.add(current)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for dx, dy, move_cost in motions:

            neighbor = (current[0] + dx, current[1] + dy)

            if not (0 <= neighbor[0] < cols and
                    0 <= neighbor[1] < rows):
                continue

            if grid[neighbor[1]][neighbor[0]] != 0:
                continue

            # Prevent diagonal corner cutting
            if dx != 0 and dy != 0:
                if grid[current[1]][current[0] + dx] != 0 or \
                   grid[current[1] + dy][current[0]] != 0:
                    continue

            tentative_g = g_cost[current] + move_cost

            if neighbor not in g_cost or tentative_g < g_cost[neighbor]:
                came_from[neighbor] = current
                g_cost[neighbor] = tentative_g
                f = tentative_g + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f, neighbor))

    return None
