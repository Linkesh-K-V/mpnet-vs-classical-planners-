# compare_planner.py

import os
import sys
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from astar import astar
from rrt_star_improved import rrt_star, collision_free, edge_collision_free
from mpnet_training.mpnet_model import MPNet


# --------------------------------------------------
# Config
# --------------------------------------------------
SAMPLE_PATH = os.path.join(
    "data", "rrt_star", "final_samples", "sample_map0_1.pt"
)
CHECKPOINT_PATH = "checkpoints/mpnet_best.pth"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_STEPS       = 200      # max MPNet rollout steps
STEP_SIZE       = 6.0      # max pixels per step
GOAL_THRESHOLD  = 8.0      # success radius

print(f"Device: {DEVICE}")


# --------------------------------------------------
# Metrics helpers
# --------------------------------------------------
def path_length(path):
    if path is None or len(path) < 2:
        return 0.0
    pts = np.array(path, dtype=np.float64)
    return float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))


def path_smoothness(path):
    """Mean squared turning angle — lower = smoother."""
    if path is None or len(path) < 3:
        return 0.0
    pts   = np.array(path, dtype=np.float64)
    total, count = 0.0, 0
    for i in range(1, len(pts) - 1):
        v1 = pts[i - 1] - pts[i]
        v2 = pts[i + 1] - pts[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cos_a  = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        total += np.arccos(cos_a) ** 2
        count += 1
    return float(total / count) if count > 0 else 0.0


def check_collisions(path, grid):
    """Returns number of collision events along the path."""
    if path is None or len(path) < 1:
        return -1
    n = 0
    for p in path:
        if not collision_free(p, grid):
            n += 1
    for i in range(len(path) - 1):
        if not edge_collision_free(path[i], path[i + 1], grid):
            n += 1
    return n


def print_metrics(name, path, grid, reached_goal):
    col   = check_collisions(path, grid)
    leng  = path_length(path)
    smooth = path_smoothness(path)
    pts   = len(path) if path else 0
    print(f"  {name:<8} | reached={reached_goal} | pts={pts:4d} | "
          f"length={leng:7.1f} | smooth={smooth:.4f} | collisions={col}")


# --------------------------------------------------
# Load sample
# --------------------------------------------------
if not os.path.exists(SAMPLE_PATH):
    sys.exit(f"[!] Sample not found: {SAMPLE_PATH}")

sample = torch.load(SAMPLE_PATH, weights_only=True)

grid  = sample["map"].numpy().astype(np.float32)
start = tuple(int(x) for x in sample["start"].tolist())
goal  = tuple(int(x) for x in sample["goal"].tolist())
H, W  = grid.shape

print(f"\nMap: {W}x{H}  |  Start: {start}  |  Goal: {goal}")


# --------------------------------------------------
# A* Path
# --------------------------------------------------
path_astar = astar(grid, start, goal)
astar_ok   = path_astar is not None and len(path_astar) > 1


# --------------------------------------------------
# RRT* Path
# --------------------------------------------------
path_rrt = rrt_star(start, goal, grid)
rrt_ok   = path_rrt is not None and len(path_rrt) > 1


# --------------------------------------------------
# MPNet Inference
# --------------------------------------------------
if not os.path.exists(CHECKPOINT_PATH):
    sys.exit(f"[!] Checkpoint not found: {CHECKPOINT_PATH}")

model = MPNet().to(DEVICE)
ckpt  = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)

# Handle both raw state_dict and checkpoint dict
if "model_state" in ckpt:
    model.load_state_dict(ckpt["model_state"])
else:
    model.load_state_dict(ckpt)

model.eval()

grid_tensor = torch.tensor(grid).unsqueeze(0).unsqueeze(0).to(DEVICE)
goal_arr    = np.array(goal, dtype=np.float32)

mp_path     = [start]
current     = np.array(start, dtype=np.float32)
mp_reached  = False

for step in range(MAX_STEPS):
    cur_t  = torch.tensor(current).unsqueeze(0).to(DEVICE)
    goal_t = torch.tensor(goal_arr).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        next_pt = model(grid_tensor, cur_t, goal_t).cpu().numpy().squeeze()

    # Clamp step size
    direction = next_pt - current
    norm      = np.linalg.norm(direction)
    if norm > STEP_SIZE:
        direction = direction / norm * STEP_SIZE
    next_pt = current + direction

    # Clip to map bounds
    next_pt[0] = np.clip(next_pt[0], 0, W - 1)
    next_pt[1] = np.clip(next_pt[1], 0, H - 1)

    mp_path.append(tuple(next_pt.tolist()))   # keep as float, no int conversion

    if np.linalg.norm(next_pt - goal_arr) < GOAL_THRESHOLD:
        mp_path.append(goal)
        mp_reached = True
        break

    current = next_pt

mp_path_arr = np.array(mp_path)


# --------------------------------------------------
# Print metrics
# --------------------------------------------------
print("\n" + "=" * 65)
print(f"{'Planner':<8} | reached | pts | length | smooth | collisions")
print("=" * 65)
print_metrics("A*",    path_astar,   grid, astar_ok)
print_metrics("RRT*",  path_rrt,     grid, rrt_ok)
print_metrics("MPNet", mp_path,      grid, mp_reached)
print("=" * 65)


# --------------------------------------------------
# Visualisation
# --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(grid, cmap="gray_r", origin="upper")

if astar_ok:
    pa = np.array(path_astar)
    ax.plot(pa[:, 0], pa[:, 1], "b-",      linewidth=2, label="A*")

if rrt_ok:
    pr = np.array(path_rrt)
    ax.plot(pr[:, 0], pr[:, 1], "orange",  linewidth=2, label="RRT*")

ax.plot(mp_path_arr[:, 0], mp_path_arr[:, 1],
        "purple", linewidth=2, label="MPNet")

ax.scatter(*start, c="lime",    s=150, zorder=6, label="Start",
           edgecolors="black", linewidths=0.8)
ax.scatter(*goal,  c="red",     s=150, zorder=6, label="Goal",
           edgecolors="black", linewidths=0.8)

ax.set_title("Planner Comparison: A* vs RRT* vs MPNet", fontsize=13)
ax.legend(loc="upper left", fontsize=10)
ax.set_xlabel("x (pixels)")
ax.set_ylabel("y (pixels)")
plt.tight_layout()
plt.savefig("planner_comparison.png", dpi=150)
plt.show()
print("\nSaved: planner_comparison.png")