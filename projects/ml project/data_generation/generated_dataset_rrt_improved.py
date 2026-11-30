# generate_dataset.py

import torch
import numpy as np
import os
from rrt_improved import rrt

os.makedirs("data/rrt/samples_imp", exist_ok=True)

NUM_SAMPLES_PER_MAP = 4

for map_id in range(20):

    grid = np.load(f"data/maps/map_{map_id}.npy")

    for i in range(NUM_SAMPLES_PER_MAP):

        start = np.array([1, 1])
        goal = np.array([grid.shape[1] - 2, grid.shape[0] - 2])

        path = rrt(tuple(start), tuple(goal), grid)

        # 🔥 Safe check
        if path is None or len(path) < 2:
            print(f"Skipping map {map_id}, sample {i} (no valid path)")
            continue

        sample = {
            "map": torch.tensor(grid, dtype=torch.float32),
            "start": torch.tensor(start, dtype=torch.float32),
            "goal": torch.tensor(goal, dtype=torch.float32),
            "path": torch.tensor(path, dtype=torch.float32)
        }

        torch.save(
            sample,
            f"data/rrt/samples_imp/sample_map{map_id}_{i}.pt"
        )

        print(f"✓ Saved sample_map{map_id}_{i}.pt")

print("Dataset generated successfully!")
