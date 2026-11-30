# Comparative Study of Classical, Neural (MPNet), and Hybrid 2D Motion Planning

A comparative study and implementation of **classical search/sampling planners (A\*, RRT, Bidirectional RRT\*)**, **deep neural motion planners (MPNet V1 → V4)**, and **hybrid neural-classical planners (`MPNet+RRT*` & `MPN-RRT*`)** on `100 × 100` 2D occupancy grids.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure & How Versions Were Archived](#2-repository-structure--how-versions-were-archived)
3. [Model Version History (V0 → V4)](#3-model-version-history-v0--v4)
4. [Comparative Study & Benchmark Results](#4-comparative-study--benchmark-results)
5. [Which Planner Is Best — and Why?](#5-which-planner-is-best--and-why)
6. [Algorithm Deep-Dive & Pseudocode](#6-algorithm-deep-dive--pseudocode)
7. [Personal Reference: Things to Remember](#7-personal-reference-things-to-remember)
8. [Setup & Usage](#8-setup--usage)

---

## 1. Project Overview

Motion planning asks: *Given a 2D occupancy map, a start `(sx, sy)`, and a goal `(gx, gy)`, find a collision-free path from start to goal.*

This study evaluates:
* **Part 1 — Classical Planners (`A*` vs `RRT` vs `RRT*`):** Determines which classical algorithm produces the best training trajectories (oracle) for imitation learning.
* **Part 2 — Neural & Hybrid Planners (`RRT*` vs `MPNet` vs `MPNet+RRT*` vs `MPN-RRT*`):** Evaluates whether a neural Motion Planning Network (MPNet) trained on RRT* paths can plan independently, recover via hybrid fallback (`MPNet+RRT*`), or guide RRT* sampling (`MPN-RRT*`).

Evaluation was conducted on **200 unseen test maps × 2 start–goal pairs = 400 queries** (map IDs `160009–171991`, minimum start–goal distance `40 px`, stratified into Easy `0–50 px`, Medium `50–80 px`, Hard `80+ px`).

---

## 2. Repository Structure & How Versions Were Archived

During development, multiple experimental snapshots and duplicate folders accumulated (`ml/`, `projects/mpnet/`, `projects/mpnet_training_o/`, `projects/mini/`, `model files/`). Before publishing, all byte-for-byte duplicate files and stale `__pycache__` directories were verified by SHA-256 and removed, and older prototypes were preserved under `archive/` so every stage of the project's evolution remains documented:

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── archive/
│   ├── early_prototype_v1/          # Dec 2025 – Mar 5, 2026 initial prototype (formerly ml/)
│   │   ├── checkpoints/             # Early V1/V2 weights (gitignored)
│   │   ├── data/rrt_star/           # generation_stats.json & generation_log.jsonl
│   │   ├── mpnet_training/          # Early V1 dataset, model, trainer, compare_planner.py
│   │   ├── generate_maps.py
│   │   └── evaluation_results.png
│   └── mpnet_training_v0/           # Mar 5–8 intermediate refactor (formerly mpnet_training_o/)
│       ├── dataset.py
│       ├── mpnet_model.py
│       └── train_mpnet.py
└── projects/ml project/             # Active workspace
    ├── astar.py                     # 8-connected A* planner
    ├── collision.py                 # Shared point/edge collision & path shortcutting
    ├── rrt.py                       # Single-tree RRT
    ├── rrt_improved.py              # Fixed floor-lookup & line-stepped RRT
    ├── rrt_star.py                  # Bidirectional RRT* (BiRRT* oracle)
    ├── rrt_star_improved.py         # Pre-allocated NumPy array RRT*
    ├── rrt_tree.py / rrt_star_tree.py
    ├── evaluation.py                # Self-contained Part 1 & Part 2 benchmark runner
    ├── compare_all_planner.py       # 4-planner head-to-head comparison script
    ├── benchmark.py                 # Quick planner timing script
    ├── evaluation_results.txt       # Saved quantitative evaluation summary
    ├── conf/config.yaml             # Original hyperparameter config
    ├── mpnet_training/
    │   ├── dataset.py               # Fast cached-index dataset (.mpnet_index.pkl) + flip aug
    │   ├── dataset_v2.py            # Curriculum / upgraded dataset variant
    │   ├── mpnet_model.py           # MPNet V3 (GlobalEncoder + 21x21 LocalEncoder)
    │   ├── mpnet_model_v2.py        # MPNet V4 (8x8 Global + deeper LocalEncoder)
    │   ├── train_mpnet.py           # V3 trainer (60 epochs, OneCycleLR, CSV curves)
    │   ├── train mpnet 2v.py        # V4 trainer (150 epochs, LR_MAX=3e-4)
    │   └── evaluation_mpnet.py      # Standalone MPNet evaluation
    ├── data_generation/             # Map & trajectory dataset generation scripts
    ├── visualizations/              # Path & IEEE-style planner plots + scripts
    ├── checkpoints/                 # V3 training logs & curves (60 epochs)
    ├── checkpoints_v2/              # V4 training logs & curves (150 epochs)
    ├── evaluation_results/          # Earlier V3 evaluation plots
    ├── evaluation_results_1/        # Latest evaluation plots
    └── archive/
        └── evaluation_o.py          # Early evaluation script
```

> **Note on large binaries:** `.pth` model weights (`58–259 MB` each), `.venv/`, and generated `.npy`/`.pt` datasets are excluded via `.gitignore` to stay within GitHub's `100 MB` file limit. Training CSV histories, JSON stats, and PNG figures are tracked directly.

---

## 3. Model Version History (V0 → V4)

| Version | Location | Key Architecture & Training Changes | Result / Observation |
| :--- | :--- | :--- | :--- |
| **V0 / V1** | [archive/early_prototype_v1](archive/early_prototype_v1/mpnet_training/mpnet_model.py), [archive/mpnet_training_v0](archive/mpnet_training_v0/mpnet_model.py) | 4-block ResNet CNN (`32→64→128→256`, `4×4` pool → `512-d`), 6-input `StateEncoder` (`256-d`), `768→512→256→128→2` MLP (`Sigmoid` output), `4,650,082` params. Warmup + cosine LR, `MAX_PAIRS=6`. | Learned global layout well, but `4×4` pooling compressed `100×100` maps into `25×25 px` cells—walls `1–3 px` away were invisible, causing wall-grazing predictions. |
| **V2** *(documented in V3 notes)* | — *(superseded)* | Attempted 5 simultaneous changes: curriculum learning, SGDR warm restarts, 2-step head, differentiable clearance loss, and Python-loop cropping. | **Regressed** (`5.41 px` vs `4.95 px` in V1): curriculum transitions caused regressions, SGDR spiked val loss, and Python-loop crops slowed epochs to `277–437 s`. |
| **V3** | [mpnet_model.py](projects/ml%20project/mpnet_training/mpnet_model.py), [train_mpnet.py](projects/ml%20project/mpnet_training/train_mpnet.py) | **One targeted fix:** Added a **vectorized `21×21` `LocalEncoder`** (`F.grid_sample`, `128-d` embedding) around `(cx, cy)` so `1 px = 1 px` near obstacles. Bounded residual `Tanh` step (`MAX_STEP = 15.0 px`). `4,874,434` params. Trained `60` epochs (`LR_MAX=1e-4`, `dropout=0.10`). | Best val loss `0.04735` (epoch 54), **`4.99 px` avg error**, `91.6%` within `10 px`, `61.0%` within `5 px`. Standalone success: `43.5%` (earlier run) / `53.0%` (latest run). |
| **V4** | [mpnet_model_v2.py](projects/ml%20project/mpnet_training/mpnet_model_v2.py), [train mpnet 2v.py](projects/ml%20project/mpnet_training/train%20mpnet%202v.py) | Increased `GlobalEncoder` pool from `4×4` (`512-d`) to **`8×8` (`1024-d`)**, added 3 `ResBlock`s to `LocalEncoder` (`256-d`), widened `PlannerHead` (`1536→1024→512→256→2`), trained `150` epochs (`LR_MAX=3e-4`, `dropout=0.15`). | Best val loss **`0.04671`** (epoch 141), **`4.86 px` avg error**, `91.8%` within `10 px`, `62.7%` within `5 px`. |

### Training Curves

| MPNet V3 (60 Epochs) | MPNet V4 (150 Epochs) |
| :---: | :---: |
| ![MPNet V3 Training Curves](projects/ml%20project/checkpoints/training_curves.png) | ![MPNet V4 Training Curves](projects/ml%20project/checkpoints_v2/training_curves.png) |

*(Note: Both curve plots share the hardcoded title `"MPNet V3 — Training Curves"` from the plotting helper; the right plot corresponds to `checkpoints_v2` / 150-epoch V4 training.)*

---

## 4. Comparative Study & Benchmark Results

All benchmarks below were measured on **200 unseen `100 × 100` maps × 2 pairs = 400 queries** (`evaluation_results_1/` and `evaluation_results.txt`).

### Part 1 — Classical Planners (`A*` vs `RRT` vs `RRT*`)

| Planner | Type | Success Rate | Easy (`0–50 px`) | Med (`50–80 px`) | Hard (`80+ px`) | Avg Path Length | Avg Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A\*** | Grid Search (8-dir) | **100.0%** (`400/400`) | 100.0% | 100.0% | 100.0% | **63.7 px** | **3.8 ms** |
| **RRT** | Single-Tree Sampling | **100.0%** (`400/400`) | 100.0% | 100.0% | 100.0% | 80.7 px | 5.5 ms |
| **RRT\*** (BiRRT*) | Bidirectional Optimal Sampling | **100.0%** (`400/400`) | 100.0% | 100.0% | 100.0% | 67.8 px | 13.5 ms |

![Algorithm Comparison](projects/ml%20project/evaluation_results_1/algorithm_comparison.png)

### Part 2 — Neural & Hybrid Planners (`RRT*` vs `MPNet` vs `MPNet+RRT*` vs `MPN-RRT*`)

| Planner | Strategy | Success Rate | Avg Path Length | Avg Time |
| :--- | :--- | :---: | :---: | :---: |
| **RRT\*** | Classical Bidirectional RRT* (Oracle) | **100.0%** | 67.8 px | **13.5 ms** |
| **MPNet** *(standalone, latest)* | Pure neural step-by-step rollout + 16-angle escape | 53.0% (`212/400`) | 174.5 px | 69.5 ms |
| **MPNet V3** *(standalone, earlier)* | Pure neural rollout (`checkpoints/mpnet_best.pth`) | 43.5% | 199.0 px | 139.8 ms |
| **MPNet+RRT\*** | Neural rollout with RRT* fallback when stuck | **99.8%** | 144.4 px | 181.1 ms |
| **MPN-RRT\*** | BiRRT* with 50% MPNet-guided sampling | **100.0%** | **67.6 px** | 4450.9 ms *(1480.9 ms in earlier run)* |

**Standalone MPNet Difficulty Breakdown (`evaluation_results.txt`):**
* **Easy (`0–50 px`):** `67.9%`
* **Medium (`50–80 px`):** `46.5%`
* **Hard (`80+ px`):** `31.8%`
* **Collision Safety:** `100%` of successful MPNet paths are verified collision-free.

| Planner Comparison Summary | Sample Paths on Unseen Maps |
| :---: | :---: |
| ![MPNet vs RRT*](projects/ml%20project/evaluation_results_1/mpnet_vs_rrtstar.png) | ![MPNet vs RRT* Paths](projects/ml%20project/evaluation_results_1/mpnet_vs_rrtstar_paths.png) |

---

## 5. Which Planner Is Best — and Why?

There is no single winner for every criterion; the comparative study clearly separates the winners by role:

1. **Best Overall Classical Planner on 2D `100×100` Grids: `A*`**
   * **Why:** Shortest paths (`63.7 px`), fastest runtime (`3.8 ms`), and `100%` deterministic completeness.
   * **Limitation:** Produces jagged discrete grid-cell steps `(int, int)`, making it unsuitable as a continuous waypoint oracle for MPNet and impractical in high-dimensional continuous configuration spaces.

2. **Best Training Oracle & Best Practical Continuous Planner: `RRT*` (BiRRT\*)**
   * **Why:** Achieves `100.0%` success with smooth, near-optimal continuous `(x, y)` paths (`67.8 px`, only `4.1 px` longer than grid A* and `12.9 px` shorter than RRT) in just `13.5 ms`.
   * **Why it beats RRT:** RRT is faster (`5.5 ms`) but wanders (`80.7 px` avg length). RRT* rewires neighbors to converge toward optimal paths, giving MPNet clean demonstrations to imitate.

3. **Best Path Quality Among Neural/Hybrid Approaches: `MPN-RRT*`**
   * **Why:** Combines BiRRT*'s asymptotic optimality and completeness (`100.0%` success) with MPNet's learned spatial heuristic (`50%` biased sampling), achieving the **shortest continuous average path length (`67.6 px`)**.
   * **Trade-off:** Calling a 4.87M-parameter CNN inside the inner tree-extension loop adds heavy per-iteration neural inference overhead (`~1.48s–4.45s`), making it **110×–330× slower** than pure NumPy BiRRT* (`13.5 ms`) on small `100×100` maps. Neural guidance only pays off in much harder/higher-dimensional spaces where classical sampling needs thousands of failed samples.

4. **Best Neural+Classical Reliability Compromise: `MPNet+RRT*` (Hybrid Fallback)**
   * **Why:** Uses fast greedy MPNet rollouts first and only invokes RRT* from the stalled state if MPNet gets blocked, boosting success from **`53.0%` → `99.8%`** while avoiding calling the CNN inside every RRT* rewiring iteration (`181.1 ms` vs `4450.9 ms`).

5. **Why Standalone `MPNet` (`53.0%`) Is Not Enough Alone:**
   * One-step supervised imitation learns single-step accuracy well (`91.8%` within `10 px`, `4.86 px` avg error), **but autoregressive multi-step rollout compounds small errors**. On `80+ px` maps with dense random obstacles (`15%` pixel clutter), greedy step prediction gets trapped in local dead-ends (`31.8%` Hard success) because a feedforward network has no tree/graph backtracking—which is precisely why classic MPNet literature pairs the network with a classical replanner/fallback.

---

## 6. Algorithm Deep-Dive & Pseudocode

### 6.1 A\* (8-Directional Grid Search)
Explores the grid in `f(n) = g(n) + h(n)` order with Euclidean heuristic `h` and diagonal corner-cutting prevention.

```text
ALGORITHM A_Star(grid, start, goal):
    open_set ← PriorityQueue([(0, start)])
    g_cost[start] ← 0
    came_from ← {}
    visited ← {}

    WHILE open_set is not empty:
        current ← pop_min_f(open_set)
        IF current in visited: CONTINUE
        visited.add(current)

        IF current == goal:
            RETURN reconstruct_path(came_from, start, goal)

        FOR (dx, dy, move_cost) in 8_DIRECTIONS:
            nb ← (current.x + dx, current.y + dy)
            IF out_of_bounds(nb) OR grid[nb.y][nb.x] != 0: CONTINUE
            IF dx != 0 AND dy != 0:   // Prevent diagonal corner cutting
                IF grid[current.y][current.x + dx] != 0 OR grid[current.y + dy][current.x] != 0:
                    CONTINUE
            tentative_g ← g_cost[current] + move_cost
            IF nb not in g_cost OR tentative_g < g_cost[nb]:
                came_from[nb] ← current
                g_cost[nb] ← tentative_g
                f ← tentative_g + hypot(nb.x - goal.x, nb.y - goal.y)
                push(open_set, (f, nb))
    RETURN None
```

### 6.2 RRT (Single-Tree Rapidly-Exploring Random Tree)
Samples random continuous points (with `15%` goal bias), steers by step `eps = 5.0`, checks `0.5 px` discretized edge collisions, and applies `300` shortcutting passes.

```text
ALGORITHM RRT(start, goal, grid, max_iter=5000, eps=5.0, goal_bias=0.15):
    tree ← [Node(start, parent=None)]
    FOR iter = 1 .. max_iter:
        sample ← goal IF (iter % 8 == 0 OR rand() < goal_bias) ELSE random_free_point(grid)
        near ← nearest_node(tree, sample)
        new_pt ← steer(near, sample, eps)

        IF point_free(new_pt, grid) AND edge_free(near, new_pt, grid):
            node ← tree.add(new_pt, parent=near)
            IF dist(new_pt, goal) < goal_threshold AND edge_free(new_pt, goal, grid):
                path ← extract_path(node) + [goal]
                RETURN shortcut_path(path, grid, attempts=300)
    RETURN None
```

### 6.3 Bidirectional RRT\* (BiRRT\* Oracle)
Grows two trees (`treeA` from `start`, `treeB` from `goal`), chooses the lowest-cost parent within radius `r = min(γ * sqrt(log(n)/n), 4*eps)`, rewires nearby nodes, connects trees when closer than `goal_thresh`, and refines for `n_improve = 40` iterations after first connection.

```text
ALGORITHM BiRRT_Star(start, goal, grid, max_iter=3000, eps=6.0, n_improve=40):
    treeA ← [Node(start, cost=0)],  treeB ← [Node(goal, cost=0)]
    best_cost ← ∞,  best_conn ← None,  improve ← 0

    FOR iter = 1 .. max_iter:
        IF best_conn is not None:
            improve += 1
            IF improve >= n_improve: BREAK

        (active, other, target) ← (treeA, treeB, goal) IF iter % 2 == 0 ELSE (treeB, treeA, start)
        sample ← target IF rand() < 0.08 ELSE random_point(grid)

        near ← nearest_node(active, sample)
        new_pt ← steer(near, sample, eps)
        IF NOT edge_free(near, new_pt, grid): CONTINUE

        nbrs ← nodes_within_radius(active, new_pt, r)
        best_parent, best_c ← choose_lowest_cost_parent(nbrs, new_pt, grid)
        new_node ← active.add(new_pt, parent=best_parent, cost=best_c)
        rewire_neighbors(active, nbrs, new_node, grid)

        other_near ← nearest_node(other, new_pt)
        IF dist(new_pt, other_near) < goal_thresh AND edge_free(new_pt, other_near, grid):
            total_cost ← new_node.cost + dist(new_pt, other_near) + other_near.cost
            IF total_cost < best_cost:
                best_cost ← total_cost
                best_conn ← (new_node, other_near)

    IF best_conn is None: RETURN None
    path ← extract(treeA, best_conn[0]) + reverse(extract(treeB, best_conn[1]))
    RETURN shortcut_path(path, grid, attempts=300)
```

### 6.4 MPNet V3 / V4 (Architecture, Loss & Rollout)
Predicts a bounded residual step `Δ ∈ [-MAX_STEP, +MAX_STEP]` (`MAX_STEP = 15.0 px`) from three encoders:

```text
ARCHITECTURE MPNet(map_t [B,1,100,100], state_t [B,6]):
    // state_t = [cx, cy, gx, gy, gx - cx, gy - cy] / 100.0
    crop_t ← extract_21x21_local_patch(map_t, cx, cy)   // padded with 1.0 (obstacle)
    gf     ← GlobalEncoder(map_t)                        // V3: 4x4->512d | V4: 8x8->1024d
    lf     ← LocalEncoder(crop_t)                        // V3: 128d     | V4: +ResBlocks->256d
    sf     ← StateEncoder(state_t)                       // 6 -> 128 -> 256d
    delta  ← PlannerHead(concat(gf, lf, sf))             // Tanh output in [-1, 1]^2
    next_pt ← clamp(state_t[:, :2] + delta * (15.0 / 100.0), 0.0, 1.0)
    RETURN next_pt

LOSS MPNetLoss(pred, target, state):
    pos_loss  ← SmoothL1(pred, target)
    dir_loss  ← mean(1 - cosine_similarity(pred - current, target - current))
    prog_loss ← mean(ReLU(dist(pred, goal) - dist(current, goal)))
    RETURN 0.6 * pos_loss + 0.3 * dir_loss + 0.1 * prog_loss
```

**Autoregressive Inference Rollout (`plan_mpnet`):**
```text
ALGORITHM Plan_MPNet(model, grid, start, goal, max_steps=200, max_stuck=15):
    cur ← start,  path ← [start],  stuck ← 0
    FOR step = 1 .. max_steps:
        IF dist(cur, goal) <= 8.0 OR (dist(cur, goal) <= 20.0 AND edge_free(cur, goal, grid)):
            IF edge_free(cur, goal, grid): path.append(goal)
            RETURN path

        nxt ← model(grid, normalize([cur.x, cur.y, goal.x, goal.y, goal.x-cur.x, goal.y-cur.y])) * 100.0
        IF edge_free(cur, nxt, grid) AND dist(nxt, goal) < dist(cur, goal) + 8.0:
            cur ← nxt;  path.append(cur);  stuck ← max(0, stuck - 1)
        ELSE:
            stuck += 1
            IF stuck >= max_stuck: RETURN None
            cur ← best_collision_free_escape_step(cur, goal, 16_angles, grid)  // greedy recovery
            IF cur updated: path.append(cur)
    RETURN None
```

### 6.5 Hybrid Planners (`MPNet+RRT*` and `MPN-RRT*`)
* **`MPNet+RRT*` (Sequential Fallback):** Run `Plan_MPNet`; as soon as `stuck >= MAX_STUCK`, run `BiRRT_Star(cur, goal, grid)` from the last valid waypoint and concatenate `mpnet_prefix + rrtstar_suffix` (followed by shortcutting).
* **`MPN-RRT*` (Neural-Guided Sampling):** Inside `BiRRT_Star`, replace uniform random sampling with:
  * `5%` direct goal bias
  * `50%` `model(grid, last_added_node, goal)` neural sample
  * `45%` uniform random exploration

---

## 7. Personal Reference: Things to Remember

* **Grid & Coordinate Convention:**
  * `grid` has shape `(H, W) = (100, 100)` where `0 = free`, `1 = obstacle`, indexed as **`grid[y, x]`** (`row = y`, `col = x`).
  * Coordinates in planners and MPNet are **`(x, y)`**! Mixing `(y, x)` and `(x, y)` breaks collision checking and crops.
* **Normalization Convention:**
  * Every coordinate fed into `MPNet` is divided by `MAP_SIZE = 100.0`: `[cx/100, cy/100, gx/100, gy/100, (gx-cx)/100, (gy-cy)/100]`.
  * `extract_crop` pads boundaries with `1.0` (obstacle) so the robot avoids leaving the map.
* **The `evaluation.py` V3 vs V4 Bug (Fixed):**
  * Previously, `evaluation.py` pointed `CKPT_PATH` to `checkpoints_v2/mpnet_best.pth` (V4) while hardcoding `mpnet_model.py` (V3) with `strict=False`.
  * `load_mpnet()` in [evaluation.py](projects/ml%20project/evaluation.py) now inspects `global_enc.proj.0.weight.shape[0]` (`512` → `mpnet_model.py` V3, `1024` → `mpnet_model_v2.py` V4) and enforces `strict=True`.
* **Dataset & Weights on GitHub:**
  * `.pth` weights and `data/` (`.npy` maps + `.pt` samples) are gitignored because `172,000` maps and `259 MB` checkpoints exceed GitHub limits. Keep local backups of `checkpoints_v2/mpnet_best.pth` and `checkpoints/mpnet_best.pth`.
* **Cross-OS Virtual Environment Note:**
  * `projects/ml project/.venv` was created on Windows (`Scripts/python.exe`). On Linux, create a fresh venv using `python3 -m venv .venv` and `pip install -r requirements.txt`.
* **Data Split Boundary:**
  * Maps `0–159,999` are for training/validation (`85/15` split); maps **`160,000–171,999`** are reserved unseen test maps used during evaluation.

---

## 8. Setup & Usage

```bash
# 1. Create a fresh Python environment (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Generate maps & RRT* training samples (run inside "projects/ml project")
cd "projects/ml project"
python data_generation/generate_maps.py
python data_generation/generate_rrtstar_dataset.py

# 3. Train MPNet V3 (60 epochs) or V4 (150 epochs)
python mpnet_training/train_mpnet.py
# or:
python "mpnet_training/train mpnet 2v.py"

# 4. Run full comparative evaluation (A*, RRT, RRT*, MPNet, MPNet+RRT*, MPN-RRT*)
python evaluation.py
```
