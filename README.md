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
    ├── evaluation_results.txt       # Saved V4 quantitative evaluation summary
    ├── evaluation_results_v3.txt    # Saved V3 quantitative evaluation summary
    ├── evaluation_results_corners.txt # Saved diagonal corner stress-test summary (V3)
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
    ├── evaluation_results/          # MPNet V3 evaluation plots
    ├── evaluation_results_1/        # MPNet V4 evaluation plots
    ├── evaluation_results_corners/  # Diagonal opposite-corner plots (V3)
    └── archive/
        └── evaluation_o.py          # Early evaluation script
```

> **Note on large binaries:** `.pth` model weights (`58–259 MB` each) and generated `.npy`/`.pt` datasets are excluded via `.gitignore` to stay within GitHub's `100 MB` file limit. Training CSV histories, JSON stats, and PNG figures are tracked directly.

---

## 3. Model Version History (V0 → V4)

| Version | Location | Key Architecture & Training Changes | Result / Observation |
| :--- | :--- | :--- | :--- |
| **V0 / V1** | [archive/early_prototype_v1](archive/early_prototype_v1/mpnet_training/mpnet_model.py), [archive/mpnet_training_v0](archive/mpnet_training_v0/mpnet_model.py) | 4-block ResNet CNN (`32→64→128→256`, `4×4` pool → `512-d`), 6-input `StateEncoder` (`256-d`), `768→512→256→128→2` MLP (`Sigmoid` output), `4,650,082` params. Warmup + cosine LR, `MAX_PAIRS=6`. | Learned global layout well, but `4×4` pooling compressed `100×100` maps into `25×25 px` cells—walls `1–3 px` away were invisible, causing wall-grazing predictions. |
| **V2** *(documented in V3 notes)* | — *(superseded)* | Attempted 5 simultaneous changes: curriculum learning, SGDR warm restarts, 2-step head, differentiable clearance loss, and Python-loop cropping. | **Regressed** (`5.41 px` vs `4.95 px` in V1): curriculum transitions caused regressions, SGDR spiked val loss, and Python-loop crops slowed epochs to `277–437 s`. |
| **V3** | [mpnet_model.py](projects/ml%20project/mpnet_training/mpnet_model.py), [train_mpnet.py](projects/ml%20project/mpnet_training/train_mpnet.py) | **One targeted fix:** Added a **vectorized `21×21` `LocalEncoder`** (`F.grid_sample`, `128-d` embedding) around `(cx, cy)` so `1 px = 1 px` near obstacles. Bounded residual `Tanh` step (`MAX_STEP = 15.0 px`). `4,874,434` params. Trained `60` epochs (`LR_MAX=1e-4`, `dropout=0.10`). | Best val loss `0.04735` (epoch 54), **`4.99 px` avg error**, `91.6%` within `10 px`, `61.0%` within `5 px`. **Best closed-loop planner (`79.8%` standalone, `17.0 ms`).** |
| **V4** | [mpnet_model_v2.py](projects/ml%20project/mpnet_training/mpnet_model_v2.py), [train mpnet 2v.py](projects/ml%20project/mpnet_training/train%20mpnet%202v.py) | Increased `GlobalEncoder` pool from `4×4` (`512-d`) to **`8×8` (`1024-d`)**, added 3 `ResBlock`s to `LocalEncoder` (`256-d`), widened `PlannerHead` (`1536→1024→512→256→2`), `21,618,242` params, trained `150` epochs (`LR_MAX=3e-4`, `dropout=0.15`). | Lower single-step val loss (**`0.04671`** at epoch 141, **`4.86 px`**, `91.8%` `<10 px`), but slightly weaker closed-loop rollout (`78.2%`, `23.2 ms`) than V3. |

### Training Curves

| MPNet V3 (60 Epochs) | MPNet V4 (150 Epochs) |
| :---: | :---: |
| ![MPNet V3 Training Curves](projects/ml%20project/checkpoints/training_curves.png) | ![MPNet V4 Training Curves](projects/ml%20project/checkpoints_v2/training_curves.png) |

*(Note: Both curve plots share the hardcoded title `"MPNet V3 — Training Curves"` from the plotting helper; the right plot corresponds to `checkpoints_v2` / 150-epoch V4 training.)*

---

## 4. Comparative Study & Benchmark Results

All benchmarks below were measured on **CUDA (`NVIDIA GeForce RTX 3050 Ti`)** across **200 unseen `100 × 100` maps × 2 pairs = 400 queries** (`map_160009`–`map_171991`), documented in [evaluation_results_v3.txt](projects/ml%20project/evaluation_results_v3.txt) and [evaluation_results.txt](projects/ml%20project/evaluation_results.txt).

### Part 1 — Classical Planners (`A*` vs `RRT` vs `RRT*`)

| Planner | Type | Success Rate | Easy (`0–50 px`) | Med (`50–80 px`) | Hard (`80+ px`) | Avg Path Length | Avg Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A\*** | Grid Search (8-dir) | **99.8%** (`399/400`) | 100.0% | 99.6% | 100.0% | **65.5 px** | 10.3–13.2 ms |
| **RRT** | Single-Tree Sampling | **100.0%** (`400/400`) | 100.0% | 100.0% | 100.0% | 82.2 px | **7.4–8.7 ms** |
| **RRT\*** (BiRRT*) | Bidirectional Optimal Sampling | **100.0%** (`400/400`) | 100.0% | 100.0% | 100.0% | 68.6 px | 19.9–23.8 ms |

![Algorithm Comparison](projects/ml%20project/evaluation_results_1/algorithm_comparison.png)

### Part 2 — Neural & Hybrid Planners (`RRT*` vs `MPNet V3` vs `MPNet V4` vs `MPNet+RRT*` vs `MPN-RRT*`)

| Planner | Model / Strategy | Success Rate | Easy / Med / Hard | Avg Path Length | Avg Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **RRT\*** | Classical Bidirectional RRT* (Oracle) | **100.0%** (`400/400`) | 100.0% / 100.0% / 100.0% | 68.6 px | 19.9–23.8 ms |
| **MPNet V3** *(standalone)* | `mpnet_epoch_60.pth` (`4.87M` params) | **79.8%** (`319/400`) | **88.3% / 76.0% / 74.4%** | 120.8 px | **17.0 ms** |
| **MPNet V4** *(standalone)* | `checkpoints_v2/mpnet_best.pth` (`21.62M` params) | 78.2% (`313/400`) | 85.2% / 79.0% / 51.3% | 121.7 px | 23.2 ms |
| **MPNet+RRT\* (V3)** | V3 rollout + BiRRT* fallback when stuck | **100.0%** (`400/400`) | 100.0% / 100.0% / 100.0% | 115.7 px | **22.6 ms** |
| **MPNet+RRT\* (V4)** | V4 rollout + BiRRT* fallback when stuck | **100.0%** (`400/400`) | 100.0% / 100.0% / 100.0% | 117.0 px | 31.4 ms |
| **MPN-RRT\* (V3)** | BiRRT* with 50% V3-guided sampling | **100.0%** (`400/400`) | 100.0% / 100.0% / 100.0% | **66.5 px** | 371.2 ms |
| **MPN-RRT\* (V4)** | BiRRT* with 50% V4-guided sampling | **100.0%** (`400/400`) | 100.0% / 100.0% / 100.0% | 67.1 px | 494.9 ms |

* **Collision Safety:** `100%` of successful paths across all planners are verified collision-free.
* **Key V3 vs V4 Finding:** Even though V4 has `4.4×` more parameters (`21.6M` vs `4.87M`) and slightly lower one-step validation error (`4.86 px` vs `4.99 px`), **MPNet V3 generalizes noticeably better in closed-loop rollout on Hard `80+ px` maps (`74.4%` vs `51.3%`)** and runs faster (`17.0 ms` vs `23.2 ms`).

| MPNet V3 Evaluation | MPNet V3 Paths (All 4 Planners) |
| :---: | :---: |
| ![MPNet V3 Summary](projects/ml%20project/evaluation_results/mpnet_vs_rrtstar.png) | ![MPNet V3 Paths](projects/ml%20project/evaluation_results/mpnet_vs_rrtstar_paths.png) |

| MPNet V4 Evaluation | MPNet V4 Paths (All 4 Planners) |
| :---: | :---: |
| ![MPNet V4 Summary](projects/ml%20project/evaluation_results_1/mpnet_vs_rrtstar.png) | ![MPNet V4 Paths](projects/ml%20project/evaluation_results_1/mpnet_vs_rrtstar_paths.png) |

### Part 3 — Diagonal Opposite-Corner Stress Test (`--corners`)

Every generated map clears a `6×6` free zone at all 4 corners (`CORNER_CLEAR = 6`). Testing start–goal pairs at the **diagonal opposite corners** `(3, 3) → (96, 96)` and `(96, 3) → (3, 96)` (`131.5 px` straight-line distance across `200` maps = `400` Hard queries, [evaluation_results_corners.txt](projects/ml%20project/evaluation_results_corners.txt)):

| Planner | Success Rate | Avg Path Length | Avg Time |
| :--- | :---: | :---: | :---: |
| **A\*** | **100.0%** (`400/400`) | 144.5 px | 50.6 ms |
| **RRT** | 99.2% (`397/400`) | 164.5 px | **19.1 ms** |
| **RRT\*** (BiRRT*) | **100.0%** (`400/400`) | 147.6 px | 25.9 ms |
| **MPNet V3** *(standalone)* | 35.0% (`140/400`) | 230.7 px | 31.1 ms |
| **MPNet+RRT\* (V3)** | **99.8%** (`399/400`) | 202.4 px | 50.0 ms |
| **MPN-RRT\* (V3)** | **100.0%** (`400/400`) | **144.3 px** | 477.3 ms |

* **Why standalone MPNet drops from `79.8%` to `35.0%`:** Training pairs used `MARGIN = 8` (`[8..91]`), so MPNet never trained on `0..6` corner coordinates, and `131.5 px` diagonal rollouts compound multi-step errors. **MPNet+RRT\*** recovers to `99.8%` in `50.0 ms`, and **MPN-RRT\*** achieves the shortest continuous path (`144.3 px`, even slightly shorter than `A*` at `144.5 px` and `RRT*` at `147.6 px`).

| Corner Stress-Test Summary | Corner-to-Corner Paths (All 4 Planners) |
| :---: | :---: |
| ![Corner Summary](projects/ml%20project/evaluation_results_corners/mpnet_vs_rrtstar.png) | ![Corner Paths](projects/ml%20project/evaluation_results_corners/mpnet_vs_rrtstar_paths.png) |

---

## 5. Which Planner Is Best — and Why?

The comparative study separates the winners clearly by role:

1. **Best Overall Classical Planner on 2D `100×100` Grids: `A*`**
   * **Why:** Shortest paths (`65.5 px`) with near-complete deterministic success (`99.8%`).
   * **Limitation:** Produces jagged discrete grid-cell tuples `(int, int)`, making it unsuitable as a continuous waypoint oracle for MPNet and impractical in high-dimensional continuous configuration spaces.

2. **Best Training Oracle & Best Practical Continuous Planner: `RRT*` (BiRRT\*)**
   * **Why:** Achieves `100.0%` success with smooth, near-optimal continuous `(x, y)` paths (`68.6 px`, only `3.1 px` longer than grid A* and `13.6 px` shorter than RRT) in `~20–24 ms`.
   * **Why it beats RRT:** RRT is faster (`7.4–8.7 ms`) but wanders (`82.2 px` avg length). RRT* rewires neighbors to converge toward optimal paths, giving MPNet clean demonstrations to imitate.

3. **Best Neural Architecture: `MPNet V3` (`4.87M` params) over `MPNet V4` (`21.62M` params)**
   * **Why:** **V3 achieves higher standalone success (`79.8%` vs `78.2%`), massively better Hard-map rollout (`74.4%` vs `51.3%`), faster inference (`17.0 ms` vs `23.2 ms` — actually faster than BiRRT*'s `19.9 ms`!), and shorter MPN-RRT\* paths (`66.5 px` vs `67.1 px`).** Adding `4.4×` more parameters in V4 reduced single-step Huber loss slightly (`4.86 px` vs `4.99 px`) at the expense of long-horizon rollout generalization and latency.

4. **Best Path Quality Overall: `MPN-RRT* (V3)`**
   * **Why:** Combines BiRRT*'s optimality and completeness (`100.0%` success) with MPNet V3's learned spatial heuristic (`50%` biased sampling), achieving the **shortest continuous average path length (`66.5 px`, `3.0%` shorter than classical RRT\*)**.
   * **Trade-off:** Calling a CNN inside the inner tree-extension loop adds per-iteration inference overhead (`371.2 ms` vs `19.9 ms` for pure NumPy BiRRT*) on small `100×100` maps. Neural guidance pays off most in higher-dimensional spaces where classical sampling requires thousands of failed samples.

5. **Best Neural+Classical Reliability Compromise: `MPNet+RRT* (V3)`**
   * **Why:** Runs fast greedy MPNet V3 rollout (`17.0 ms`) first and invokes BiRRT* only on the `~20%` of queries where MPNet gets stuck, achieving **`100.0%` success in `22.6 ms`** (nearly matching pure RRT* speed while resolving all standalone dead-ends).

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
* **The `evaluation.py` Weight-Loading & V3/V4 Bugs (Fixed):**
  * Checkpoints store weights under `ck['model']` (not `ck['model_state_dict']`). Previously, `evaluation.py` used `ck.get('model_state_dict', ck)` with `strict=False`, which silently evaluated random untrained weights (`~43–53%`) and mismatched V3/V4 architectures. Fixing this to read `ck['model']` with `strict=True` and auto-detect `512` (V3) vs `1024` (V4) jumped standalone MPNet to **`79.8%` (V3)** / **`78.2%` (V4)**.
  * Note: `checkpoints/mpnet_best.pth` had been overwritten at epoch 0 by an aborted rerun; the converged 60-epoch V3 weights are in **`checkpoints/mpnet_epoch_60.pth`**.
* **Dataset & Weights on GitHub:**
  * `.pth` weights and `data/` (`.npy` maps + `.pt` samples) are gitignored because `172,000` maps and `259 MB` checkpoints exceed GitHub limits. Keep local backups of `checkpoints_v2/mpnet_best.pth` and `checkpoints/mpnet_epoch_60.pth`.
* **Python Environment:**
  * Uses the system/user Linux Python (`torch`, `numpy`, `matplotlib`, `pyyaml`) without an extra virtualenv.
* **Data Split Boundary:**
  * Maps `0–159,999` are for training/validation (`85/15` split); maps **`160,000–171,999`** are reserved unseen test maps used during evaluation.

---

## 8. Setup & Usage

```bash
# 1. Install dependencies (or use a virtualenv if preferred)
pip install -r requirements.txt

# 2. Generate maps & RRT* training samples (run inside "projects/ml project")
cd "projects/ml project"
python3 data_generation/generate_maps.py
python3 data_generation/generate_rrtstar_dataset.py

# 3. Train MPNet V3 (60 epochs) or V4 (150 epochs)
python3 mpnet_training/train_mpnet.py
# or:
python3 "mpnet_training/train mpnet 2v.py"

# 4. Run comparative evaluation for V3, V4, and diagonal opposite corners (auto-detects architecture)
python3 evaluation.py --ckpt checkpoints/mpnet_epoch_60.pth --out-dir evaluation_results --out-txt evaluation_results_v3.txt
python3 evaluation.py --ckpt checkpoints_v2/mpnet_best.pth --out-dir evaluation_results_1 --out-txt evaluation_results.txt
python3 evaluation.py --corners --ckpt checkpoints/mpnet_epoch_60.pth --out-dir evaluation_results_corners --out-txt evaluation_results_corners.txt
```
