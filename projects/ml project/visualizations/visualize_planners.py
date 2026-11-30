# visualize_planners.py

import numpy as np
import matplotlib.pyplot as plt

from astar import astar
from rrt_tree import rrt
from rrt_star_tree import rrt_star


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAP_ID = 0
MAP_PATH = f"data/maps/map_{MAP_ID}.npy"

START = (5,5)
GOAL  = (95,95)


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def draw_path(ax, path, color, label):

    if path is None:
        return

    pts = np.array(path)

    ax.plot(
        pts[:,0],
        pts[:,1],
        color=color,
        linewidth=2,
        label=label
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

grid = np.load(MAP_PATH)

path_astar = astar(grid, START, GOAL)

path_rrt, tree_rrt = rrt(
    START,
    GOAL,
    grid,
    return_tree=True
)

path_rrt_star, tree_rrt_star = rrt_star(
    START,
    GOAL,
    grid,
    return_tree=True
)


fig, ax = plt.subplots(figsize=(6,6))

ax.imshow(grid, cmap="gray_r", origin="lower")

draw_path(ax, path_astar, "blue", "A*")
draw_path(ax, path_rrt, "orange", "RRT")
draw_path(ax, path_rrt_star, "green", "RRT*")

ax.scatter(*START, c="red", s=80, label="Start")
ax.scatter(*GOAL, c="cyan", s=80, label="Goal")

ax.set_title("Planner Comparison")

ax.legend()

ax.set_xlim(-0.5, 99.5)
ax.set_ylim(-0.5, 99.5)

plt.tight_layout()

plt.show()