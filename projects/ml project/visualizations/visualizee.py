# visualize_generated_map.py

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------
# Select map
# ----------------------------------------

MAP_ID = 0
MAP_PATH = f"data\others\astar\map0000_pair2.pt"

# ----------------------------------------
# Load map
# ----------------------------------------

grid = np.load(MAP_PATH)

h, w = grid.shape

print("Map shape:", grid.shape)

# ----------------------------------------
# Plot
# ----------------------------------------

fig, ax = plt.subplots(figsize=(6,6))

ax.imshow(grid, cmap="gray_r", origin="lower")

# Add clear border box
ax.set_xlim(-0.5, w - 0.5)
ax.set_ylim(-0.5, h - 0.5)

# Border style
for spine in ax.spines.values():
    spine.set_linewidth(2)
    spine.set_color("black")

# Grid lines (every 10 cells)
ax.set_xticks(np.arange(0, w, 10))
ax.set_yticks(np.arange(0, h, 10))
ax.grid(color="gray", linestyle="--", linewidth=0.4, alpha=0.6)

ax.set_title(f"Generated Map {MAP_ID}")

plt.tight_layout()
plt.show()