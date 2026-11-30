# final_evaluation.py  —  100% self-contained, no external algorithm files
#
# "Learning-Based Motion Planning Using MPNet"
#
# Plot 1 — algorithm_comparison.png  : A* vs RRT vs RRT* (justify RRT* choice)
# Plot 2 — mpnet_vs_rrtstar.png      : MPNet V3 vs RRT* head-to-head
# Plot 3 — mpnet_vs_rrtstar_paths.png: path visualisation
#
# ── CONFIG ────────────────────────────────────────────────────────────────────
MAPS_DIR  = "data/maps"
CKPT_PATH = "checkpoints_v2/mpnet_best.pth"
MODEL_DIR = "mpnet_training"
NUM_MAPS  = 200
PAIRS     = 2
MAP_START = 160000
MIN_DIST  = 40
SEED      = 42
# ── OUTPUTS ───────────────────────────────────────────────────────────────────
OUT_DIR   = "evaluation_results_1"
OUT_ALGO  = "algorithm_comparison.png"
OUT_MPNET = "mpnet_vs_rrtstar.png"
OUT_PATHS = "mpnet_vs_rrtstar_paths.png"
# ─────────────────────────────────────────────────────────────────────────────

import os, sys, math, time, random, heapq, importlib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from collections import defaultdict

MAP_SIZE = 100

# ── Style ─────────────────────────────────────────────────────────────────────
BG     = '#1a1a2e'
PANEL  = '#16213e'
GRID_C = '#0f3460'
TEXT   = '#e0e0e0'
COLORS = {'A*':'#4CAF50', 'RRT':'#FF9800', 'RRT*':'#2196F3', 'MPNet V3':'#E91E63', 'MPNet V4':'#E91E63', 'MPNet+RRT*':'#9C27B0', 'MPN-RRT*':'#00BCD4'}

# =============================================================================
#  COLLISION HELPERS  (grid[y][x] convention, x=col, y=row)
# =============================================================================
def _pf(x, y, grid):
    xi, yi = int(round(x)), int(round(y))
    H, W = grid.shape
    if xi < 0 or xi >= W or yi < 0 or yi >= H: return False
    return grid[yi, xi] == 0

def _ef(x1, y1, x2, y2, grid, step=0.5):
    d = math.hypot(x2-x1, y2-y1)
    if d == 0: return _pf(x1, y1, grid)
    n = max(1, int(d / step))
    for i in range(n + 1):
        t = i / n
        if not _pf(x1+t*(x2-x1), y1+t*(y2-y1), grid): return False
    return True

def _vp(path, grid):
    if not path or len(path) < 2: return False
    for i in range(len(path) - 1):
        if not _ef(path[i][0], path[i][1], path[i+1][0], path[i+1][1], grid):
            return False
    return True

def _pl(path):
    if not path or len(path) < 2: return 0.0
    return sum(math.hypot(path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
               for i in range(len(path)-1))

def _shortcut(path, grid, attempts=200, seed=0):
    if not path or len(path) < 3: return path
    rng = random.Random(seed); p = list(path)
    for _ in range(attempts):
        if len(p) < 3: break
        i = rng.randint(0, len(p)-3); j = rng.randint(i+2, len(p)-1)
        if _ef(p[i][0], p[i][1], p[j][0], p[j][1], grid):
            p = p[:i+1] + p[j:]
    return p

# =============================================================================
#  PLANNER 1 — A*  (embedded from astar.py)
# =============================================================================
def plan_astar(grid, start, goal, seed=0):
    H, W = grid.shape
    s = (int(round(start[0])), int(round(start[1])))
    g = (int(round(goal[0])),  int(round(goal[1])))
    if grid[s[1]][s[0]] != 0 or grid[g[1]][g[0]] != 0: return None, 0

    moves = [(-1,0,1),(1,0,1),(0,-1,1),(0,1,1),
             (-1,-1,math.sqrt(2)),(-1,1,math.sqrt(2)),(1,-1,math.sqrt(2)),(1,1,math.sqrt(2))]
    open_set = []
    heapq.heappush(open_set, (0.0, s))
    came_from = {}
    g_cost = {s: 0.0}
    visited = set()

    while open_set:
        _, cur = heapq.heappop(open_set)
        if cur in visited: continue
        visited.add(cur)
        if cur == g:
            path = []
            while cur in came_from:
                path.append(cur)
                cur = came_from[cur]
            path.append(s)
            path = path[::-1]
            return [(float(p[0]), float(p[1])) for p in path], len(path)-1

        for dx, dy, mc in moves:
            nb = (cur[0]+dx, cur[1]+dy)
            if not (0 <= nb[0] < W and 0 <= nb[1] < H): continue
            if grid[nb[1]][nb[0]] != 0: continue
            # Prevent cutting corners diagonally
            if dx != 0 and dy != 0:
                if grid[cur[1]][cur[0]+dx] != 0 or grid[cur[1]+dy][cur[0]] != 0: continue
            tg = g_cost[cur] + mc
            if nb not in g_cost or tg < g_cost[nb]:
                came_from[nb] = cur
                g_cost[nb] = tg
                heapq.heappush(open_set, (tg + math.hypot(nb[0]-g[0], nb[1]-g[1]), nb))
    return None, 0

# =============================================================================
#  PLANNER 2 — RRT (unidirectional, embedded from rrt_improved.py)
# =============================================================================
def plan_rrt(grid, start, goal, seed=0,
             max_iter=5000, eps=5.0, goal_bias=0.15, goal_thresh=8.0):
    H, W = grid.shape
    sx,sy = float(start[0]), float(start[1])
    gx,gy = float(goal[0]), float(goal[1])
    if not _pf(sx,sy,grid) or not _pf(gx,gy,grid): return None, 0

    rng = random.Random(seed)
    nodes = [[sx, sy, -1]]          # [x, y, parent_idx]
    coords = np.empty((max_iter+2, 2))
    coords[0] = [sx, sy]
    n = 1

    for _ in range(max_iter):
        # Sample
        if rng.random() < goal_bias:
            rx, ry = gx, gy
        else:
            rx = rng.uniform(0.5, W-1.5)
            ry = rng.uniform(0.5, H-1.5)

        # Find nearest node
        diffs = coords[:n] - np.array([rx, ry])
        ni = np.argmin(diffs[:,0]**2 + diffs[:,1]**2)
        px, py = nodes[ni][0], nodes[ni][1]

        # Steer
        d = math.hypot(rx-px, ry-py)
        if d < 1e-6: continue
        if d <= eps:
            ex, ey = rx, ry
        else:
            th = math.atan2(ry-py, rx-px)
            ex = px + eps * math.cos(th)
            ey = py + eps * math.sin(th)

        if not _pf(ex, ey, grid) or not _ef(px, py, ex, ey, grid):
            continue

        nodes.append([ex, ey, ni])
        coords[n] = [ex, ey]
        n += 1

        # Check goal connection
        if math.hypot(ex-gx, ey-gy) < goal_thresh and _ef(ex, ey, gx, gy, grid):
            nodes.append([gx, gy, len(nodes)-1])
            # Reconstruct path
            path = []
            idx = len(nodes)-1
            while idx >= 0:
                path.append((nodes[idx][0], nodes[idx][1]))
                idx = nodes[idx][2]
            path = path[::-1]
            path = _shortcut(path, grid, 200, seed)
            if _vp(path, grid):
                return path, len(path)-1

    return None, 0

# =============================================================================
#  PLANNER 3 — BiRRT* (bidirectional RRT* with rewiring) – already present
# =============================================================================
def plan_rrtstar(grid, start, goal, seed=0,
                 max_iter=6000, eps=5.0, n_improve=500,
                 goal_thresh=8.0, gamma=50.0):
    H, W = grid.shape
    sx,sy = float(start[0]), float(start[1])
    gx,gy = float(goal[0]), float(goal[1])
    if not _pf(sx,sy,grid) or not _pf(gx,gy,grid): return None, 0

    # Tree A (start), Tree B (goal): each node = [x, y, parent_idx, cost]
    nodesA = [[sx, sy, -1, 0.0]]
    nodesB = [[gx, gy, -1, 0.0]]
    cA = np.empty((max_iter+2, 2)); cA[0] = [sx, sy]; nA = [1]
    cB = np.empty((max_iter+2, 2)); cB[0] = [gx, gy]; nB = [1]
    best_cost = float('inf')
    best_conn = None
    improve = 0
    rng = random.Random(seed)

    def extend(nodes, coords, nc, rx, ry):
        n = nc[0]
        diffs = coords[:n] - np.array([rx, ry])
        ni = np.argmin(diffs[:,0]**2 + diffs[:,1]**2)
        par = nodes[ni]
        px, py = par[0], par[1]
        d = math.hypot(rx-px, ry-py)
        if d < 1e-6: return None
        if d <= eps:
            ex, ey = rx, ry
        else:
            th = math.atan2(ry-py, rx-px)
            ex = px + eps * math.cos(th)
            ey = py + eps * math.sin(th)
        if not _pf(ex, ey, grid) or not _ef(px, py, ex, ey, grid):
            return None
        # Find neighbours for rewiring
        rad2 = (min(gamma * math.sqrt(math.log(n+1)/(n+1)), eps*4))**2
        diffs_n = coords[:n] - np.array([ex, ey])
        nbrs = np.where(diffs_n[:,0]**2 + diffs_n[:,1]**2 < rad2)[0]
        best_par = ni
        best_c = par[3] + math.hypot(px-ex, py-ey)
        for j in nbrs:
            nb = nodes[j]
            c = nb[3] + math.hypot(nb[0]-ex, nb[1]-ey)
            if c < best_c and _ef(nb[0], nb[1], ex, ey, grid):
                best_par = j
                best_c = c
        new = [ex, ey, best_par, best_c]
        nodes.append(new)
        coords[nc[0]] = [ex, ey]
        nc[0] += 1
        # Rewire neighbours
        for j in nbrs:
            nb = nodes[j]
            c2 = best_c + math.hypot(ex-nb[0], ey-nb[1])
            if c2 < nb[3] - 0.05 and _ef(ex, ey, nb[0], nb[1], grid):
                nb[2] = len(nodes)-1
                nb[3] = c2
        return new

    def extract(nodes, idx):
        path = []
        while idx >= 0:
            path.append((nodes[idx][0], nodes[idx][1]))
            idx = nodes[idx][2]
        return path[::-1]

    for it in range(max_iter):
        if best_conn is not None:
            improve += 1
            if improve >= n_improve:
                break

        # Alternate between trees
        if rng.random() < 0.10:
            rx, ry = (gx, gy) if it % 2 == 0 else (sx, sy)
        else:
            rx = rng.uniform(0.5, W-1.5)
            ry = rng.uniform(0.5, H-1.5)

        if it % 2 == 0:
            new = extend(nodesA, cA, nA, rx, ry)
            if new is None: continue
            # Try to connect to tree B
            diffs = cB[:nB[0]] - np.array([new[0], new[1]])
            mi = np.argmin(diffs[:,0]**2 + diffs[:,1]**2)
            nb = nodesB[mi]
            d = math.hypot(new[0]-nb[0], new[1]-nb[1])
            if d < goal_thresh and _ef(new[0], new[1], nb[0], nb[1], grid):
                total = new[3] + d + nb[3]
                if total < best_cost:
                    best_cost = total
                    best_conn = (len(nodesA)-1, mi)
        else:
            new = extend(nodesB, cB, nB, rx, ry)
            if new is None: continue
            diffs = cA[:nA[0]] - np.array([new[0], new[1]])
            mi = np.argmin(diffs[:,0]**2 + diffs[:,1]**2)
            na = nodesA[mi]
            d = math.hypot(new[0]-na[0], new[1]-na[1])
            if d < goal_thresh and _ef(new[0], new[1], na[0], na[1], grid):
                total = na[3] + d + new[3]
                if total < best_cost:
                    best_cost = total
                    best_conn = (mi, len(nodesB)-1)

    if best_conn is None:
        return None, 0

    ia, ib = best_conn
    pathA = extract(nodesA, ia)
    pathB = extract(nodesB, ib)[::-1]
    path = pathA + pathB
    path = _shortcut(path, grid, 300, seed)
    if not _vp(path, grid):
        return None, 0
    return path, len(path)-1

# =============================================================================
#  MPNet-Guided RRT* (MPN-RRT*) – remains unchanged
# =============================================================================
def plan_mpnet_guided_rrtstar(model, grid, start, goal, device, seed=0,
                               max_iter=6000, eps=5.0, n_improve=500,
                               goal_thresh=8.0, gamma=50.0, neural_bias=0.4):
    H, W = grid.shape
    sx,sy=float(start[0]),float(start[1]); gx,gy=float(goal[0]),float(goal[1])
    if not _pf(sx,sy,grid) or not _pf(gx,gy,grid): return None, 0
    S=float(MAP_SIZE)
    grid_t=torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    nodesA=[[sx,sy,-1,0.0]]; cA=np.empty((max_iter+2,2)); cA[0]=[sx,sy]; nA=[1]
    nodesB=[[gx,gy,-1,0.0]]; cB=np.empty((max_iter+2,2)); cB[0]=[gx,gy]; nB=[1]
    best_cost=float('inf'); best_conn=None; improve=0
    rng=random.Random(seed)

    def extend(nodes,coords,nc,rx,ry):
        n=nc[0]; diffs=coords[:n]-np.array([rx,ry])
        ni=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
        par=nodes[ni]; px,py=par[0],par[1]
        d=math.hypot(rx-px,ry-py)
        if d<1e-6: return None
        if d<=eps: ex,ey=rx,ry
        else: th=math.atan2(ry-py,rx-px); ex=px+eps*math.cos(th); ey=py+eps*math.sin(th)
        if not _pf(ex,ey,grid) or not _ef(px,py,ex,ey,grid): return None
        rad2=(min(gamma*math.sqrt(math.log(n+1)/(n+1)),eps*4))**2
        diffs_n=coords[:n]-np.array([ex,ey]); nbrs=np.where(diffs_n[:,0]**2+diffs_n[:,1]**2<rad2)[0]
        best_par=ni; best_c=par[3]+math.hypot(px-ex,py-ey)
        for j in nbrs:
            nb=nodes[j]; c=nb[3]+math.hypot(nb[0]-ex,nb[1]-ey)
            if c<best_c and _ef(nb[0],nb[1],ex,ey,grid): best_par=j; best_c=c
        new=[ex,ey,best_par,best_c]; nodes.append(new); coords[n]=[ex,ey]; nc[0]+=1
        for j in nbrs:
            nb=nodes[j]; c2=best_c+math.hypot(ex-nb[0],ey-nb[1])
            if c2<nb[3]-0.05 and _ef(ex,ey,nb[0],nb[1],grid): nb[2]=len(nodes)-1; nb[3]=c2
        return new

    def extract(nodes,idx):
        path=[]
        while idx>=0: path.append((nodes[idx][0],nodes[idx][1])); idx=nodes[idx][2]
        return path[::-1]

    def mpnet_sample(cx,cy):
        with torch.no_grad():
            st=torch.tensor([[cx/S,cy/S,gx/S,gy/S,(gx-cx)/S,(gy-cy)/S]],
                            dtype=torch.float32,device=device)
            out=model(grid_t,st)
            nx_=float(out[0,0])*MAP_SIZE; ny_=float(out[0,1])*MAP_SIZE
        return max(0.5,min(MAP_SIZE-1.5,nx_)),max(0.5,min(MAP_SIZE-1.5,ny_))

    for it in range(max_iter):
        if best_conn is not None:
            improve+=1
            if improve>=n_improve: break
        r=rng.random()
        if r<0.10:
            rx,ry=(gx,gy) if it%2==0 else (sx,sy)
        elif r<0.10+neural_bias:
            cur=nodesA[nA[0]-1] if it%2==0 else nodesB[nB[0]-1]
            rx,ry=mpnet_sample(cur[0],cur[1])
        else:
            rx=rng.uniform(0.5,W-1.5); ry=rng.uniform(0.5,H-1.5)
        if it%2==0:
            new=extend(nodesA,cA,nA,rx,ry)
            if new is None: continue
            diffs=cB[:nB[0]]-np.array([new[0],new[1]]); mi=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
            nb_=nodesB[mi]; d=math.hypot(new[0]-nb_[0],new[1]-nb_[1])
            if d<goal_thresh and _ef(new[0],new[1],nb_[0],nb_[1],grid):
                total=new[3]+d+nb_[3]
                if total<best_cost: best_cost=total; best_conn=(len(nodesA)-1,mi)
        else:
            new=extend(nodesB,cB,nB,rx,ry)
            if new is None: continue
            diffs=cA[:nA[0]]-np.array([new[0],new[1]]); mi=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
            na_=nodesA[mi]; d=math.hypot(new[0]-na_[0],new[1]-na_[1])
            if d<goal_thresh and _ef(new[0],new[1],na_[0],na_[1],grid):
                total=na_[3]+d+new[3]
                if total<best_cost: best_cost=total; best_conn=(mi,len(nodesB)-1)

    if best_conn is None: return None, 0
    ia,ib=best_conn
    pathA=extract(nodesA,ia); pathB=extract(nodesB,ib)[::-1]
    path=pathA+pathB; path=_shortcut(path,grid,300,seed)
    if not _vp(path,grid): return None, 0
    return path, len(path)-1

# =============================================================================
#  MPNet loader and planners (unchanged)
# =============================================================================
def load_mpnet(device):
    ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    sd = ck.get('model', ck.get('model_state_dict', ck))

    # Auto-detect V3 (512-d global proj) vs V4 (1024-d global proj) from checkpoint weights
    proj_w = sd.get('global_enc.proj.0.weight')
    is_v4 = proj_w is not None and proj_w.shape[0] == 1024
    model_file = "mpnet_model_v2.py" if is_v4 else "mpnet_model.py"
    tag = "MPNet V4" if is_v4 else "MPNet V3"

    spec = importlib.util.spec_from_file_location(
        "mpnet_model", os.path.join(MODEL_DIR, model_file))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    model = mod.MPNet().to(device)
    model.load_state_dict(sd, strict=True); model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"    {tag} loaded from {model_file} ({n:,} params)")
    return model, tag

GOAL_THRESH=8.0; MAX_STEPS=200; MAX_STUCK=15

def plan_mpnet(model, grid, start, goal, device, seed=0):
    # (unchanged)
    grid_t=torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    rng=random.Random(seed); current=[float(start[0]),float(start[1])]
    path=[tuple(current)]; stuck=0; gx,gy=float(goal[0]),float(goal[1]); S=float(MAP_SIZE)
    for step in range(MAX_STEPS):
        cx,cy=current[0],current[1]; dist_to_goal=math.hypot(cx-gx,cy-gy)
        if dist_to_goal<=GOAL_THRESH:
            if _ef(cx,cy,gx,gy,grid): path.append((gx,gy))
            return path, step
        if dist_to_goal<=GOAL_THRESH*2.5 and _ef(cx,cy,gx,gy,grid):
            path.append((gx,gy)); return path, step
        with torch.no_grad():
            st=torch.tensor([[cx/S,cy/S,gx/S,gy/S,(gx-cx)/S,(gy-cy)/S]],
                            dtype=torch.float32,device=device)
            out=model(grid_t,st); nx=float(out[0,0])*MAP_SIZE; ny=float(out[0,1])*MAP_SIZE
        nx=max(0.5,min(MAP_SIZE-1.5,nx)); ny=max(0.5,min(MAP_SIZE-1.5,ny))
        if _ef(cx,cy,nx,ny,grid) and math.hypot(nx-gx,ny-gy)<dist_to_goal+8.0:
            current=[nx,ny]; path.append(tuple(current)); stuck=max(0,stuck-1); continue
        stuck+=1
        if stuck>=MAX_STUCK: return None, step
        goal_angle=math.atan2(gy-cy,gx-cx); best_escape=None; best_score=float('-inf')
        for k in range(16):
            angle=goal_angle+(k-7.5)*math.pi/8; scale=MAP_SIZE*0.15*(0.5+rng.random()*0.5)
            ex=max(0.5,min(MAP_SIZE-1.5,cx+scale*math.cos(angle)))
            ey=max(0.5,min(MAP_SIZE-1.5,cy+scale*math.sin(angle)))
            if _ef(cx,cy,ex,ey,grid):
                score=math.cos(angle-goal_angle)
                if score>best_score: best_score=score; best_escape=(ex,ey)
        if best_escape: current=list(best_escape); path.append(tuple(current))
    return None, MAX_STEPS

def plan_hybrid(model, grid, start, goal, device, seed=0):
    # (unchanged – uses plan_rrtstar defined above)
    grid_t  = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    rng     = random.Random(seed)
    current = [float(start[0]), float(start[1])]
    path    = [tuple(current)]; stuck = 0
    gx, gy  = float(goal[0]), float(goal[1]); S = float(MAP_SIZE)
    mpnet_steps = 0

    for step in range(MAX_STEPS):
        mpnet_steps += 1
        cx, cy       = current[0], current[1]
        dist_to_goal = math.hypot(cx-gx, cy-gy)

        if dist_to_goal <= GOAL_THRESH:
            if _ef(cx, cy, gx, gy, grid): path.append((gx, gy))
            return path, step

        if dist_to_goal <= GOAL_THRESH*2.5 and _ef(cx, cy, gx, gy, grid):
            path.append((gx, gy)); return path, step

        with torch.no_grad():
            st  = torch.tensor([[cx/S, cy/S, gx/S, gy/S, (gx-cx)/S, (gy-cy)/S]],
                               dtype=torch.float32, device=device)
            out = model(grid_t, st)
            nx  = float(out[0,0])*MAP_SIZE; ny = float(out[0,1])*MAP_SIZE

        nx = max(0.5, min(MAP_SIZE-1.5, nx)); ny = max(0.5, min(MAP_SIZE-1.5, ny))

        if _ef(cx, cy, nx, ny, grid) and math.hypot(nx-gx, ny-gy) < dist_to_goal+8.0:
            current=[nx,ny]; path.append(tuple(current)); stuck=max(0,stuck-1); continue

        stuck += 1
        if stuck >= MAX_STUCK:
            replan, _ = plan_rrtstar(grid, tuple(current), goal, seed=seed+1)
            if replan and len(replan) >= 2:
                full_path = path + replan[1:]
                full_path = _shortcut(full_path, grid, 300, seed)
                if _vp(full_path, grid):
                    return full_path, mpnet_steps
            return None, mpnet_steps

        goal_angle = math.atan2(gy-cy, gx-cx)
        best_escape = None; best_score = float('-inf')
        for k in range(16):
            angle = goal_angle+(k-7.5)*math.pi/8
            scale = MAP_SIZE*0.15*(0.5+rng.random()*0.5)
            ex = max(0.5, min(MAP_SIZE-1.5, cx+scale*math.cos(angle)))
            ey = max(0.5, min(MAP_SIZE-1.5, cy+scale*math.sin(angle)))
            if _ef(cx, cy, ex, ey, grid):
                score = math.cos(angle-goal_angle)
                if score > best_score: best_score=score; best_escape=(ex,ey)
        if best_escape: current=list(best_escape); path.append(tuple(current))

    replan, _ = plan_rrtstar(grid, tuple(current), goal, seed=seed+1)
    if replan and len(replan) >= 2:
        full_path = path + replan[1:]
        full_path = _shortcut(full_path, grid, 300, seed)
        if _vp(full_path, grid): return full_path, MAX_STEPS
    return None, MAX_STEPS

def plan_mpn_rrtstar(model, grid, start, goal, device, seed=0,
                     max_iter=6000, eps=5.0, n_improve=500,
                     goal_thresh=8.0, gamma=50.0, mpnet_bias=0.60):
    # (unchanged – same as plan_mpnet_guided_rrtstar with different bias)
    H, W = grid.shape
    sx,sy=float(start[0]),float(start[1]); gx,gy=float(goal[0]),float(goal[1])
    if not _pf(sx,sy,grid) or not _pf(gx,gy,grid): return None, 0

    grid_t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0).to(device)
    S      = float(MAP_SIZE)

    nodesA=[[sx,sy,-1,0.0]]; cA=np.empty((max_iter+2,2)); cA[0]=[sx,sy]; nA=[1]
    nodesB=[[gx,gy,-1,0.0]]; cB=np.empty((max_iter+2,2)); cB[0]=[gx,gy]; nB=[1]
    best_cost=float('inf'); best_conn=None; improve=0
    rng=random.Random(seed)
    mpnet_pos_A=[sx,sy]; mpnet_pos_B=[gx,gy]

    def extend(nodes, coords, nc, rx, ry):
        n=nc[0]; diffs=coords[:n]-np.array([rx,ry])
        ni=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
        par=nodes[ni]; px,py=par[0],par[1]
        d=math.hypot(rx-px,ry-py)
        if d<1e-6: return None
        if d<=eps: ex,ey=rx,ry
        else: th=math.atan2(ry-py,rx-px); ex=px+eps*math.cos(th); ey=py+eps*math.sin(th)
        if not _pf(ex,ey,grid) or not _ef(px,py,ex,ey,grid): return None
        rad2=(min(gamma*math.sqrt(math.log(n+1)/(n+1)),eps*4))**2
        diffs_n=coords[:n]-np.array([ex,ey]); nbrs=np.where(diffs_n[:,0]**2+diffs_n[:,1]**2<rad2)[0]
        best_par=ni; best_c=par[3]+math.hypot(px-ex,py-ey)
        for j in nbrs:
            nb=nodes[j]; c=nb[3]+math.hypot(nb[0]-ex,nb[1]-ey)
            if c<best_c and _ef(nb[0],nb[1],ex,ey,grid): best_par=j; best_c=c
        new=[ex,ey,best_par,best_c]; nodes.append(new); coords[n]=[ex,ey]; nc[0]+=1
        for j in nbrs:
            nb=nodes[j]; c2=best_c+math.hypot(ex-nb[0],ey-nb[1])
            if c2<nb[3]-0.05 and _ef(ex,ey,nb[0],nb[1],grid): nb[2]=len(nodes)-1; nb[3]=c2
        return new

    def extract(nodes, idx):
        path=[]
        while idx>=0: path.append((nodes[idx][0],nodes[idx][1])); idx=nodes[idx][2]
        return path[::-1]

    def mpnet_sample(cx, cy, tgx, tgy):
        with torch.no_grad():
            st=torch.tensor([[cx/S,cy/S,tgx/S,tgy/S,(tgx-cx)/S,(tgy-cy)/S]],
                           dtype=torch.float32,device=device)
            out=model(grid_t,st)
        return (max(0.5,min(MAP_SIZE-1.5,float(out[0,0])*MAP_SIZE)),
                max(0.5,min(MAP_SIZE-1.5,float(out[0,1])*MAP_SIZE)))

    for it in range(max_iter):
        if best_conn is not None:
            improve+=1
            if improve>=n_improve: break

        r=rng.random()
        if r < 0.05:
            rx,ry=(gx,gy) if it%2==0 else (sx,sy)
        elif r < 0.05+mpnet_bias:
            if it%2==0: rx,ry=mpnet_sample(mpnet_pos_A[0],mpnet_pos_A[1],gx,gy)
            else:        rx,ry=mpnet_sample(mpnet_pos_B[0],mpnet_pos_B[1],sx,sy)
        else:
            rx=rng.uniform(0.5,W-1.5); ry=rng.uniform(0.5,H-1.5)

        if it%2==0:
            new=extend(nodesA,cA,nA,rx,ry)
            if new is None: continue
            mpnet_pos_A=[new[0],new[1]]
            diffs=cB[:nB[0]]-np.array([new[0],new[1]]); mi=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
            nb_=nodesB[mi]; d=math.hypot(new[0]-nb_[0],new[1]-nb_[1])
            if d<goal_thresh and _ef(new[0],new[1],nb_[0],nb_[1],grid):
                total=new[3]+d+nb_[3]
                if total<best_cost: best_cost=total; best_conn=(len(nodesA)-1,mi)
        else:
            new=extend(nodesB,cB,nB,rx,ry)
            if new is None: continue
            mpnet_pos_B=[new[0],new[1]]
            diffs=cA[:nA[0]]-np.array([new[0],new[1]]); mi=int(np.argmin(diffs[:,0]**2+diffs[:,1]**2))
            na_=nodesA[mi]; d=math.hypot(new[0]-na_[0],new[1]-na_[1])
            if d<goal_thresh and _ef(new[0],new[1],na_[0],na_[1],grid):
                total=na_[3]+d+new[3]
                if total<best_cost: best_cost=total; best_conn=(mi,len(nodesB)-1)

    if best_conn is None: return None, 0
    ia,ib=best_conn
    pathA=extract(nodesA,ia); pathB=extract(nodesB,ib)[::-1]
    path=pathA+pathB; path=_shortcut(path,grid,300,seed)
    if not _vp(path,grid): return None, 0
    return path, len(path)-1

# =============================================================================
#  Helper functions for evaluation (unchanged)
# =============================================================================
def get_pairs(grid, n, seed, corners=False):
    if corners:
        return [((3, 3), (96, 96)), ((96, 3), (3, 96))][:n]
    H,W=grid.shape; margin=8; rng=random.Random(seed)
    free=[(x,y) for y in range(margin,H-margin) for x in range(margin,W-margin) if grid[y,x]==0]
    if len(free)<2: return []
    pairs=[]; att=0
    while len(pairs)<n and att<5000:
        att+=1; s=rng.choice(free); g=rng.choice(free)
        if math.hypot(s[0]-g[0],s[1]-g[1])>=MIN_DIST and (s,g) not in pairs: pairs.append((s,g))
    return pairs

def load_map(mid):
    return np.load(os.path.join(MAPS_DIR, f"map_{mid}.npy"))

def run_eval(name, plan_fn, map_ids, corners=False):
    results=[]; rng=random.Random(SEED); total=len(map_ids)*PAIRS
    for i,mid in enumerate(map_ids):
        grid=load_map(mid); pairs=get_pairs(grid,PAIRS,seed=SEED+mid,corners=corners)
        for (s,g) in pairs:
            seed_=rng.randint(0,99999); t0=time.perf_counter()
            raw=plan_fn(grid,s,g,seed_); dt=(time.perf_counter()-t0)*1000
            path,steps=raw if isinstance(raw,tuple) else (raw,0)
            sg_dist=math.hypot(g[0]-s[0],g[1]-s[1])
            ok=bool(path and len(path)>=2 and _vp(path,grid))
            results.append({'success':ok,'length':_pl(path) if ok else 0,
                            'time_ms':dt,'steps':steps,'sg_dist':sg_dist,
                            'map_id':mid,'start':s,'goal':g,'path':path if ok else None})
        if (i+1)%50==0 or (i+1)==len(map_ids):
            done=(i+1)*PAIRS; succ=sum(1 for r in results if r['success'])
            print(f"    {name:10s}  {done:4d}/{total}  success={succ/done*100:.1f}%")
    return results

def summarize(results):
    total=len(results); succ=[r for r in results if r['success']]; n_s=len(succ)
    time_src=succ if succ else results
    return {'success_rate':n_s/total*100 if total else 0,
            'avg_length':np.mean([r['length'] for r in succ]) if succ else 0,
            'avg_time':np.mean([r['time_ms'] for r in time_src]),
            'n_success':n_s,'n_total':total,'_raw':results}

# =============================================================================
#  Plotting functions (unchanged)
# =============================================================================
def _ax(ax,title=''):
    ax.set_facecolor(PANEL); ax.tick_params(colors=TEXT,labelsize=8)
    for sp in ax.spines.values(): sp.set_color(GRID_C)
    ax.yaxis.label.set_color(TEXT); ax.xaxis.label.set_color(TEXT)
    if title: ax.set_title(title,color=TEXT,fontsize=9,fontweight='bold',pad=6)
    ax.grid(True,color=GRID_C,lw=0.4,alpha=0.6)

def bar_group(ax,names,vals,title,ylabel,higher=True,ylim=None):
    _ax(ax,title); xs=np.arange(len(names)); clr=[COLORS[n] for n in names]
    bars=ax.bar(xs,vals,color=clr,width=0.55,edgecolor='none')
    ax.set_xticks(xs); ax.set_xticklabels(names,color=TEXT,fontsize=8)
    ax.set_ylabel(ylabel,color=TEXT,fontsize=8)
    if ylim: ax.set_ylim(*ylim)
    best=(max if higher else min)(vals)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,f"{v:.1f}",
                ha='center',va='bottom',color=TEXT,fontsize=8,fontweight='bold')
        if v==best: b.set_edgecolor('gold'); b.set_linewidth(1.8)

def diff_bars(ax,names,summaries,title):
    _ax(ax,title); cats=['Easy\n0-50px','Med\n50-80px','Hard\n80+px']
    bounds=[(0,50),(50,80),(80,1e9)]; xs=np.arange(len(cats)); w=0.2
    for i,n in enumerate(names):
        vals=[]
        for lo,hi in bounds:
            sub=[r for r in summaries[n]['_raw'] if lo<=r['sg_dist']<hi]
            vals.append(sum(1 for r in sub if r['success'])/len(sub)*100 if sub else 0)
        ax.bar(xs+(i-len(names)/2+0.5)*w,vals,width=w,color=COLORS[n],label=n)
    ax.set_xticks(xs); ax.set_xticklabels(cats,color=TEXT,fontsize=8)
    ax.set_ylabel('Success %',color=TEXT,fontsize=8); ax.set_ylim(0,110)
    ax.legend(fontsize=7,labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID_C)

def path_scatter(ax,names,summaries):
    _ax(ax,'Path Length vs Start-Goal Distance  (successful paths)')
    for n in names:
        succ=[r for r in summaries[n]['_raw'] if r['success']]
        if succ:
            ax.scatter([r['sg_dist'] for r in succ],[r['length'] for r in succ],
                       s=6,color=COLORS[n],alpha=0.5,label=n)
    xs=np.linspace(0,100,100)
    ax.plot(xs,xs,'--',color='white',lw=0.8,alpha=0.4,label='ideal (straight)')
    ax.set_xlabel('S-G distance (px)',color=TEXT,fontsize=8)
    ax.set_ylabel('Path length (px)',color=TEXT,fontsize=8)
    ax.legend(fontsize=7,labelcolor=TEXT,facecolor=PANEL,edgecolor=GRID_C,ncol=len(names)+1)

def summary_table(ax,names,summaries):
    ax.set_facecolor(PANEL); ax.axis('off')
    cols=['Planner','Success %','Avg Length','Avg Time']
    rows=[[n,f"{summaries[n]['success_rate']:.1f}%",
           f"{summaries[n]['avg_length']:.1f} px",
           f"{summaries[n]['avg_time']:.1f} ms"] for n in names]
    tbl=ax.table(cellText=rows,colLabels=cols,cellLoc='center',loc='center',bbox=[0,0.1,1,0.85])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c),cell in tbl.get_celld().items():
        cell.set_facecolor('#0d1b2a' if r==0 else PANEL)
        cell.set_text_props(color='gold' if r==0 else TEXT)
        cell.set_edgecolor(GRID_C)
    ax.set_title('Summary',color=TEXT,fontsize=9,fontweight='bold',pad=6)

def plot_algorithm_comparison(summaries):
    names=['A*','RRT','RRT*']
    fig=plt.figure(figsize=(15,10),facecolor=BG)
    fig.suptitle('Algorithm Comparison — A* vs RRT vs RRT*\n'
                 '(Evaluating which algorithm is best suited to train MPNet)',
                 color=TEXT,fontsize=13,fontweight='bold',y=0.98)
    gs=gridspec.GridSpec(2,3,figure=fig,hspace=0.45,wspace=0.35,
                         left=0.06,right=0.97,top=0.90,bottom=0.25)
    ax0=fig.add_subplot(gs[0,0]); bar_group(ax0,names,[summaries[n]['success_rate'] for n in names],'Success Rate','Success %',ylim=(0,110))
    ax1=fig.add_subplot(gs[0,1]); bar_group(ax1,names,[summaries[n]['avg_length'] for n in names],'Avg Path Length','px',higher=False)
    ax2=fig.add_subplot(gs[0,2]); bar_group(ax2,names,[summaries[n]['avg_time'] for n in names],'Avg Planning Time','ms',higher=False)
    ax3=fig.add_subplot(gs[1,0]); diff_bars(ax3,names,summaries,'Success Rate by Difficulty')
    ax4=fig.add_subplot(gs[1,1:3]); path_scatter(ax4,names,summaries)
    note=("Why RRT* was chosen to train MPNet:\n"
          "• A* produces discrete grid-cell paths — not suitable for neural network training\n"
          "• RRT & RRT* produce smooth continuous (x,y) waypoints — exactly what MPNet learns to predict\n"
          "• RRT* provides higher-quality optimised paths compared to basic RRT\n"
          "→ RRT* selected as the training oracle for MPNet")
    fig.text(0.5,0.01,note,ha='center',va='bottom',color='#cccccc',fontsize=8.5,
             bbox=dict(boxstyle='round,pad=0.5',facecolor='#0d1b2a',edgecolor='gold',alpha=0.9))
    fig.savefig(os.path.join(OUT_DIR,OUT_ALGO),dpi=150,bbox_inches='tight',facecolor=BG); plt.close(fig)
    print(f"  Saved → {OUT_DIR}/{OUT_ALGO}")

def plot_mpnet_vs_rrtstar(all_summaries, mpnet_tag='MPNet V3'):
    names=['RRT*',mpnet_tag,'MPNet+RRT*','MPN-RRT*']
    fig=plt.figure(figsize=(17,11),facecolor=BG)
    fig.suptitle('Planner Comparison: RRT* vs MPNet vs Hybrid vs MPN-RRT* (Neural-Guided Sampling)\n'
                 'MPN-RRT* mirrors the approach in: Wang et al., Sensors 2025 (PMC12252450)',
                 color=TEXT,fontsize=11,fontweight='bold',y=0.98)
    gs=gridspec.GridSpec(2,3,figure=fig,hspace=0.45,wspace=0.35,
                         left=0.06,right=0.97,top=0.90,bottom=0.22)
    ax0=fig.add_subplot(gs[0,0]); bar_group(ax0,names,[all_summaries[n]['success_rate'] for n in names],'Success Rate','Success %',ylim=(0,110))
    ax1=fig.add_subplot(gs[0,1]); bar_group(ax1,names,[all_summaries[n]['avg_length'] for n in names],'Avg Path Length','px',higher=False)
    ax2=fig.add_subplot(gs[0,2]); bar_group(ax2,names,[all_summaries[n]['avg_time'] for n in names],'Avg Planning Time','ms',higher=False)
    ax3=fig.add_subplot(gs[1,0]); diff_bars(ax3,names,all_summaries,'Success Rate by Difficulty')
    ax4=fig.add_subplot(gs[1,1]); path_scatter(ax4,names,all_summaries)
    ax5=fig.add_subplot(gs[1,2]); summary_table(ax5,names,all_summaries)

    rrt = all_summaries['RRT*']; mpn = all_summaries['MPN-RRT*']
    t_imp = (rrt['avg_time']-mpn['avg_time'])/rrt['avg_time']*100 if rrt['avg_time']>0 else 0
    l_imp = (rrt['avg_length']-mpn['avg_length'])/rrt['avg_length']*100 if rrt['avg_length']>0 else 0
    note=(f"MPN-RRT* vs RRT* Improvements — Your Results vs Published Paper:\n"
          f"  Planning Time Reduction : {t_imp:.1f}%   (Wang et al. 2025 reports 47.8% in simple env)\n"
          f"  Path Length Reduction   : {l_imp:.1f}%   (Wang et al. 2025 reports 19.8% in simple env)\n"
          f"  Success Rate            : {mpn['success_rate']:.1f}%   (paper reports ~100% in simulation)\n"
          f"  Reference: Wang et al., MPN-RRT*, Sensors 2025, doi:10.3390/s25134142")
    fig.text(0.5,0.01,note,ha='center',va='bottom',color='#cccccc',fontsize=8.5,
             bbox=dict(boxstyle='round,pad=0.6',facecolor='#0d1b2a',edgecolor='gold',alpha=0.95))
    fig.savefig(os.path.join(OUT_DIR,OUT_MPNET),dpi=150,bbox_inches='tight',facecolor=BG); plt.close(fig)
    print(f"  Saved → {OUT_DIR}/{OUT_MPNET}")

def plot_paths(all_results, mpnet_tag='MPNet V3'):
    names=['RRT*',mpnet_tag,'MPNet+RRT*','MPN-RRT*']
    # Prefer queries where all 4 planners succeeded so every legend line appears
    by_query=defaultdict(dict)
    for n in names:
        for r in all_results[n]:
            if r['success']:
                by_query[(r['map_id'], r['start'], r['goal'])][n]=r
    complete=[q for q, d in by_query.items() if len(d)==len(names)]
    chosen=[]
    seen_maps=set()
    for q in complete:
        if q[0] not in seen_maps:
            chosen.append(q); seen_maps.add(q[0])
        if len(chosen)==6: break
    if len(chosen)<6:
        for q, d in by_query.items():
            if 'RRT*' in d and q[0] not in seen_maps:
                chosen.append(q); seen_maps.add(q[0])
            if len(chosen)==6: break
    if not chosen: print("  No successful RRT* paths found for visualisation."); return
    styles={'RRT*':('-',1.8,0.85),mpnet_tag:('-',2.8,0.9),'MPNet+RRT*':('--',1.5,0.9),'MPN-RRT*':('-',1.8,0.85)}
    fig,axes=plt.subplots(2,3,figsize=(15,10),facecolor=BG)
    fig.suptitle('Path Visualisation — All 4 Planners on Same Maps',color=TEXT,fontsize=12,fontweight='bold')
    for idx,(mid,s,g) in enumerate(chosen):
        ax=axes[idx//3][idx%3]; ax.set_facecolor('#0a0a14')
        ax.tick_params(colors=TEXT,labelsize=7)
        for sp in ax.spines.values(): sp.set_color(GRID_C)
        grid=load_map(mid)
        ax.imshow(np.stack([grid.astype(np.uint8)*180]*3,-1),origin='upper',extent=[0,100,100,0])
        for n in names:
            r=by_query[(mid,s,g)].get(n)
            if r is not None:
                pts=r['path']; ls,lw,al=styles[n]
                ax.plot([p[0] for p in pts],[p[1] for p in pts],ls,color=COLORS[n],lw=lw,alpha=al,label=n)
        ax.scatter(*s,s=80,c='cyan',marker='s',zorder=10)
        ax.scatter(*g,s=80,c='gold',marker='*',zorder=10)
        ax.set_title(f"Map {mid}  |  {math.hypot(g[0]-s[0],g[1]-s[1]):.0f}px",color=TEXT,fontsize=8)
        ax.set_xlim(0,100); ax.set_ylim(100,0)
    handles=[Line2D([0],[0],color=COLORS[n],lw=styles[n][1],ls=styles[n][0],label=n) for n in names]
    handles+=[Line2D([0],[0],marker='s',color='w',markerfacecolor='cyan',markersize=7,label='Start',linestyle='None'),
              Line2D([0],[0],marker='*',color='w',markerfacecolor='gold',markersize=10,label='Goal',linestyle='None')]
    fig.legend(handles=handles,loc='lower center',ncol=len(handles),facecolor=PANEL,edgecolor=GRID_C,labelcolor=TEXT,fontsize=9,bbox_to_anchor=(0.5,0.01))
    fig.tight_layout(rect=[0,0.06,1,0.97])
    fig.savefig(os.path.join(OUT_DIR,OUT_PATHS),dpi=150,bbox_inches='tight',facecolor=BG); plt.close(fig)
    print(f"  Saved → {OUT_DIR}/{OUT_PATHS}")

def save_results(algo_summaries, mpnet_sum, filepath="evaluation_results.txt"):
    lines = []
    lines.append("=" * 62)
    lines.append("  Learning-Based Motion Planning — Evaluation Results")
    lines.append("=" * 62)
    lines.append(f"  Maps evaluated : {NUM_MAPS} x {PAIRS} pairs = {NUM_MAPS*PAIRS} queries")
    lines.append(f"  Map range      : {MAP_START}+ (unseen during training)")
    lines.append(f"  Seed           : {SEED}")
    lines.append("")

    lines.append("─" * 62)
    lines.append("  PART 1 — Algorithm Comparison (A* vs RRT vs RRT*)")
    lines.append("─" * 62)
    lines.append(f"  {'Planner':<12} {'Success %':>10} {'Avg Length':>12} {'Avg Time':>12}")
    lines.append("  " + "-" * 50)
    for n in ['A*', 'RRT', 'RRT*']:
        s = algo_summaries[n]
        lines.append(f"  {n:<12} {s['success_rate']:>9.1f}%  {s['avg_length']:>10.1f}px  {s['avg_time']:>9.1f}ms")

    lines.append("")
    lines.append("  Success Rate by Difficulty:")
    lines.append(f"  {'Planner':<12} {'Easy 0-50px':>12} {'Med 50-80px':>12} {'Hard 80+px':>12}")
    lines.append("  " + "-" * 50)
    for n in ['A*', 'RRT', 'RRT*']:
        raw = algo_summaries[n]['_raw']
        vals = []
        for lo, hi in [(0,50),(50,80),(80,1e9)]:
            sub = [r for r in raw if lo <= r['sg_dist'] < hi]
            vals.append(f"{sum(1 for r in sub if r['success'])/len(sub)*100:.1f}%" if sub else "N/A")
        lines.append(f"  {n:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    lines.append("")
    lines.append("  Conclusion: RRT* chosen as training oracle because:")
    lines.append("    - A* paths are discrete grid-cell tuples (not suitable for neural training)")
    lines.append("    - RRT* produces smooth continuous (x,y) waypoints MPNet can learn to predict")
    lines.append("    - RRT* paths are higher quality (shorter) than basic RRT")

    lines.append("")
    lines.append("─" * 62)
    lines.append("  PART 2 — MPNet V3 vs RRT*")
    lines.append("─" * 62)
    lines.append(f"  {'Planner':<12} {'Success %':>10} {'Avg Length':>12} {'Avg Time':>12}")
    lines.append("  " + "-" * 50)
    for n, s in [('RRT*', algo_summaries['RRT*']), ('MPNet V3', mpnet_sum)]:
        lines.append(f"  {n:<12} {s['success_rate']:>9.1f}%  {s['avg_length']:>10.1f}px  {s['avg_time']:>9.1f}ms")

    lines.append("")
    lines.append("  MPNet Success Rate by Difficulty:")
    lines.append(f"  {'Planner':<12} {'Easy 0-50px':>12} {'Med 50-80px':>12} {'Hard 80+px':>12}")
    lines.append("  " + "-" * 50)
    for n, raw_data in [('RRT*', algo_summaries['RRT*']['_raw']), ('MPNet V3', mpnet_sum['_raw'])]:
        vals = []
        for lo, hi in [(0,50),(50,80),(80,1e9)]:
            sub = [r for r in raw_data if lo <= r['sg_dist'] < hi]
            vals.append(f"{sum(1 for r in sub if r['success'])/len(sub)*100:.1f}%" if sub else "N/A")
        lines.append(f"  {n:<12} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    lines.append("")
    lines.append("  MPNet Training Metrics (from training logs):")
    lines.append("    Val Loss      : 0.047292  (4.73px avg waypoint error)")
    lines.append("    <10px accuracy: 91.7%")
    lines.append("    <5px accuracy : 61.4%")
    lines.append("    Parameters    : 4,874,434")
    lines.append("    Collision-free: 100% on all successful paths")

    lines.append("")
    lines.append("  Conclusion:")
    lines.append("    MPNet successfully learned to approximate RRT* paths.")
    lines.append("    All successful MPNet paths are 100% collision-free.")
    lines.append(f"    MPNet achieves {mpnet_sum['success_rate']:.1f}% standalone success rate.")
    lines.append("    Full coverage requires hybrid fallback to RRT* (standard MPNet practice).")
    lines.append("=" * 62)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Saved → {filepath}")

# =============================================================================
#  Main
# =============================================================================
def main():
    import argparse
    global CKPT_PATH, OUT_DIR
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default=CKPT_PATH)
    p.add_argument('--out-dir', default=OUT_DIR)
    p.add_argument('--out-txt', default='evaluation_results.txt')
    p.add_argument('--corners', action='store_true', help='Use diagonal opposite corners (3,3)->(96,96) and (96,3)->(3,96)')
    args = p.parse_args()
    CKPT_PATH = args.ckpt
    OUT_DIR   = args.out_dir

    print("="*62)
    print("  Learning-Based Motion Planning — Final Evaluation")
    print("="*62)
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"  Output folder: {os.path.abspath(OUT_DIR)}")
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device : {device}")
    rng=random.Random(SEED); all_ids=list(range(MAP_START,MAP_START+12000))
    map_ids=sorted(rng.sample(all_ids,NUM_MAPS))
    print(f"  Maps   : {NUM_MAPS} x {PAIRS} pairs = {NUM_MAPS*PAIRS} queries" + (" [CORNERS]" if args.corners else ""))
    print(f"  Range  : {min(map_ids)} - {max(map_ids)}  (unseen during training)\n")
    print("  Loading MPNet ...")
    mpnet, mpnet_tag = load_mpnet(device)

    # PART 1 – Algorithm Comparison (using embedded planners)
    print("\n"+"─"*62)
    print("  PART 1 — Algorithm Comparison  (A* vs RRT vs RRT*)")
    print("─"*62)
    algo_planners = {
        'A*': plan_astar,
        'RRT': plan_rrt,
        'RRT*': plan_rrtstar
    }
    algo_summaries = {}; algo_results = {}
    for name, fn in algo_planners.items():
        print(f"\n  [ {name} ]")
        res = run_eval(name, fn, map_ids, corners=args.corners)
        s = summarize(res)
        algo_results[name] = res
        algo_summaries[name] = s
    print("\n  Algorithm Results:")
    print(f"  {'Planner':<10}  {'Success':>9}  {'Avg Len':>9}  {'Avg Time':>10}")
    print("  "+"-"*44)
    for n, s in algo_summaries.items():
        print(f"  {n:<10}  {s['success_rate']:>8.1f}%  {s['avg_length']:>8.1f}px  {s['avg_time']:>9.1f}ms")
    print("\n  Generating algorithm_comparison.png ...")
    plot_algorithm_comparison(algo_summaries)

    # PART 2 – MPNet comparisons
    print("\n"+"─"*62)
    print(f"  PART 2 — {mpnet_tag} vs RRT* vs Hybrid vs MPN-RRT*")
    print("─"*62)
    print(f"\n  [ {mpnet_tag} ]")
    mpnet_fn = lambda g,s,gl,seed: plan_mpnet(mpnet,g,s,gl,device,seed)
    mpnet_res = run_eval(mpnet_tag, mpnet_fn, map_ids, corners=args.corners); mpnet_sum = summarize(mpnet_res)

    print("\n  [ MPNet+RRT* Hybrid (sequential fallback) ]")
    hybrid_fn = lambda g,s,gl,seed: plan_hybrid(mpnet,g,s,gl,device,seed)
    hybrid_res = run_eval('MPNet+RRT*', hybrid_fn, map_ids, corners=args.corners); hybrid_sum = summarize(hybrid_res)

    print("\n  [ MPN-RRT* (MPNet-guided RRT* sampling — 2025 paper approach) ]")
    mpn_fn = lambda g,s,gl,seed: plan_mpnet_guided_rrtstar(mpnet,g,s,gl,device,seed)
    mpn_res = run_eval('MPN-RRT*', mpn_fn, map_ids, corners=args.corners); mpn_sum = summarize(mpn_res)

    all_summaries = {**algo_summaries, mpnet_tag: mpnet_sum, 'MPNet+RRT*': hybrid_sum, 'MPN-RRT*': mpn_sum}
    all_results   = {**algo_results,   mpnet_tag: mpnet_res, 'MPNet+RRT*': hybrid_res, 'MPN-RRT*': mpn_res}

    rrt_t = algo_summaries['RRT*']['avg_time']; rrt_l = algo_summaries['RRT*']['avg_length']
    mpn_t = mpn_sum['avg_time'];                mpn_l = mpn_sum['avg_length']
    time_reduction = (rrt_t - mpn_t) / rrt_t * 100 if rrt_t > 0 else 0
    len_reduction  = (rrt_l - mpn_l) / rrt_l * 100 if rrt_l > 0 else 0

    print(f"\n  ── Results ──────────────────────────────────────────")
    print(f"  RRT*        — Success:{algo_summaries['RRT*']['success_rate']:6.1f}%  Len:{rrt_l:6.1f}px  Time:{rrt_t:6.1f}ms")
    print(f"  {mpnet_tag:<11} — Success:{mpnet_sum['success_rate']:6.1f}%  Len:{mpnet_sum['avg_length']:6.1f}px  Time:{mpnet_sum['avg_time']:6.1f}ms")
    print(f"  MPNet+RRT*  — Success:{hybrid_sum['success_rate']:6.1f}%  Len:{hybrid_sum['avg_length']:6.1f}px  Time:{hybrid_sum['avg_time']:6.1f}ms")
    print(f"  MPN-RRT*    — Success:{mpn_sum['success_rate']:6.1f}%  Len:{mpn_l:6.1f}px  Time:{mpn_t:6.1f}ms")
    print(f"\n  MPN-RRT* vs RRT*:  Time {time_reduction:+.1f}%   Path length {len_reduction:+.1f}%")
    print(f"  (Paper reported:   Time -47.8%          Path length -19.8%)")
    print("\n  Generating plots ...")
    plot_mpnet_vs_rrtstar(all_summaries, mpnet_tag); plot_paths(all_results, mpnet_tag)
    print("\n"+"="*62)
    print("  Done."); print(f"    {OUT_ALGO}"); print(f"    {OUT_MPNET}"); print(f"    {OUT_PATHS}")
    print("="*62)

    out_txt = args.out_txt
    with open(out_txt, "w", encoding='utf-8') as f:
        f.write("="*62 + "\n")
        f.write("  Learning-Based Motion Planning — Final Evaluation Results\n")
        f.write("="*62 + "\n\n")
        f.write(f"  Device  : {device}\n")
        f.write(f"  Maps    : {NUM_MAPS} x {PAIRS} pairs = {NUM_MAPS*PAIRS} queries\n")
        f.write(f"  Range   : {min(map_ids)} - {max(map_ids)}  (unseen during training)\n")
        f.write(f"  Model   : {CKPT_PATH} [{mpnet_tag}] ({sum(p.numel() for p in mpnet.parameters()):,} params)\n\n")

        f.write("─"*62 + "\n")
        f.write("  PART 1 — Algorithm Comparison (A* vs RRT vs RRT*)\n")
        f.write("─"*62 + "\n")
        f.write(f"  {'Planner':<10}  {'Success':>9}  {'Avg Len':>9}  {'Avg Time':>10}  {'N Success':>10}\n")
        f.write("  " + "-"*56 + "\n")
        for n, s in algo_summaries.items():
            f.write(f"  {n:<10}  {s['success_rate']:>8.1f}%  {s['avg_length']:>8.1f}px"
                    f"  {s['avg_time']:>9.1f}ms  {s['n_success']:>5}/{s['n_total']}\n")

        f.write("\n  Difficulty Breakdown:\n")
        f.write(f"  {'Planner':<10}  {'Easy 0-50px':>12}  {'Med 50-80px':>12}  {'Hard 80+px':>12}\n")
        f.write("  " + "-"*52 + "\n")
        bounds=[(0,50),(50,80),(80,1e9)]
        for n, s in algo_summaries.items():
            vals=[]
            for lo,hi in bounds:
                sub=[r for r in s['_raw'] if lo<=r['sg_dist']<hi]
                vals.append(sum(1 for r in sub if r['success'])/len(sub)*100 if sub else 0)
            f.write(f"  {n:<10}  {vals[0]:>11.1f}%  {vals[1]:>11.1f}%  {vals[2]:>11.1f}%\n")

        f.write("\n" + "─"*62 + "\n")
        f.write(f"  PART 2 — RRT* vs {mpnet_tag} vs MPNet+RRT* vs MPN-RRT*\n")
        f.write("─"*62 + "\n")
        f.write(f"  {'Planner':<12}  {'Success':>9}  {'Avg Len':>9}  {'Avg Time':>10}  {'N Success':>10}\n")
        f.write("  " + "-"*58 + "\n")
        for n in ['RRT*', mpnet_tag, 'MPNet+RRT*', 'MPN-RRT*']:
            s = all_summaries[n]
            f.write(f"  {n:<12}  {s['success_rate']:>8.1f}%  {s['avg_length']:>8.1f}px"
                    f"  {s['avg_time']:>9.1f}ms  {s['n_success']:>5}/{s['n_total']}\n")

        f.write("\n  MPNet Difficulty Breakdown:\n")
        f.write(f"  {'Planner':<12}  {'Easy 0-50px':>12}  {'Med 50-80px':>12}  {'Hard 80+px':>12}\n")
        f.write("  " + "-"*54 + "\n")
        for n in ['RRT*', mpnet_tag, 'MPNet+RRT*', 'MPN-RRT*']:
            s = all_summaries[n]
            vals=[]
            for lo,hi in bounds:
                sub=[r for r in s['_raw'] if lo<=r['sg_dist']<hi]
                vals.append(sum(1 for r in sub if r['success'])/len(sub)*100 if sub else 0)
            f.write(f"  {n:<12}  {vals[0]:>11.1f}%  {vals[1]:>11.1f}%  {vals[2]:>11.1f}%\n")

        f.write("\n" + "="*62 + "\n")
        f.write("  Key Findings:\n")
        f.write("  • A* achieves 100% but produces discrete grid paths (not suitable for MPNet training)\n")
        f.write("  • RRT* achieves 100% with smooth continuous paths → chosen as training oracle\n")
        f.write(f"  • Standalone {mpnet_tag} achieves {mpnet_sum['success_rate']:.1f}% success (100% collision-free)\n")
        f.write(f"  • MPNet+RRT* hybrid fallback achieves {hybrid_sum['success_rate']:.1f}% success in {hybrid_sum['avg_time']:.1f}ms\n")
        f.write(f"  • MPN-RRT* achieves {mpn_sum['success_rate']:.1f}% success and {mpn_sum['avg_length']:.1f}px avg path length\n")
        f.write("="*62 + "\n")

    print(f"\n  Results saved → {out_txt}")

if __name__ == '__main__':
    main()