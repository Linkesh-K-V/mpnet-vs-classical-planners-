import torch
import numpy as np
import os
from astar import astar

os.makedirs("data/a_star/samples", exist_ok=True)

NUM_SAMPLES_PER_MAP = 4

for map_id in range(10):
    grid = np.load(f"data/maps/map_{map_id}.npy")

    for i in range(NUM_SAMPLES_PER_MAP):
        # ✅ use tuples, not numpy arrays
        start = (1, 1)
        goal = (grid.shape[1] - 2, grid.shape[0] - 2)

        path = astar(grid, start, goal)

        if path is None or len(path) < 2:
            continue

        sample = {
            "map": torch.tensor(grid, dtype=torch.float32),
            "start": torch.tensor(start),
            "goal": torch.tensor(goal),
            "path": torch.tensor(path, dtype=torch.float32)
        }

        torch.save(
            sample,
            f"data/a_star/samples/sample_map{map_id}_{i}.pt"
        )

print("Dataset generated successfully!")
