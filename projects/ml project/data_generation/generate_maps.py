import numpy as np
import os

print("Current working directory:", os.getcwd())

MAP_SIZE      = 100
NUM_MAPS      = 172000
OBSTACLE_PROB = 0.15
CORNER_CLEAR  = 6    # clear NxN area around each corner — guarantees
                     # start/goal always has free space even after obstacles

os.makedirs("data/maps", exist_ok=True)

for i in range(NUM_MAPS):
    grid = (np.random.rand(MAP_SIZE, MAP_SIZE) < OBSTACLE_PROB).astype(np.int8)

    # Free all 4 borders
    grid[0, :]  = 0
    grid[-1, :] = 0
    grid[:, 0]  = 0
    grid[:, -1] = 0

    # Free a CORNER_CLEAR x CORNER_CLEAR area at each corner
    # Top-left
    grid[0:CORNER_CLEAR, 0:CORNER_CLEAR]     = 0
    # Top-right
    grid[0:CORNER_CLEAR, -CORNER_CLEAR:]     = 0
    # Bottom-left
    grid[-CORNER_CLEAR:, 0:CORNER_CLEAR]     = 0
    # Bottom-right
    grid[-CORNER_CLEAR:, -CORNER_CLEAR:]     = 0

    np.save(f"data/maps/map_{i}.npy", grid)

    if (i + 1) % 10000 == 0:
        print(f"  {i+1:,} / {NUM_MAPS:,} maps generated", flush=True)

print("Maps generated successfully!")