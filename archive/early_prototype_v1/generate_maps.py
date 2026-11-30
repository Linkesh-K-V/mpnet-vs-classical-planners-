import numpy as np
import os

print("Current working directory:", os.getcwd())


MAP_SIZE = 100
NUM_MAPS = 172000
OBSTACLE_PROB = 0.15

os.makedirs("data/maps", exist_ok=True)

for i in range(NUM_MAPS):
    grid = (np.random.rand(MAP_SIZE, MAP_SIZE) < OBSTACLE_PROB).astype(np.int8)

    # keep borders free
    grid[0, :] = 0
    grid[-1, :] = 0
    grid[:, 0] = 0
    grid[:, -1] = 0

    np.save(f"data/maps/map_{i}.npy", grid)

print("Maps generated successfully!")
