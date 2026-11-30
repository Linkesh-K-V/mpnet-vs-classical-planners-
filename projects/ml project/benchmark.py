import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mpnet_training"))

from astar import astar
from rrt import rrt
from rrt_improved import rrt as rrt_impr
from rrt_star import rrt_star
from rrt_star_improved import rrt_star as rrt_star_impr

from collision import verify_path
from mpnet_model import MPNet, MAP_SIZE


# --------------------------------
# Path length calculation
# --------------------------------
def path_length(path):

    if path is None or len(path) < 2:
        return np.inf

    length = 0
    for i in range(len(path)-1):

        x1,y1 = path[i]
        x2,y2 = path[i+1]

        length += np.hypot(x2-x1,y2-y1)

    return length


# --------------------------------
# MPNet inference
# --------------------------------
def run_mpnet(model, grid, start, goal, max_steps=60):

    device = next(model.parameters()).device

    map_t = torch.tensor(grid,dtype=torch.float32)\
            .unsqueeze(0).unsqueeze(0).to(device)

    current = np.array(start,dtype=float)

    path=[tuple(current)]

    for _ in range(max_steps):

        cx=current[0]/MAP_SIZE
        cy=current[1]/MAP_SIZE
        gx=goal[0]/MAP_SIZE
        gy=goal[1]/MAP_SIZE

        state=torch.tensor([[cx,cy,gx,gy,gx-cx,gy-cy]],
                           dtype=torch.float32).to(device)

        with torch.no_grad():
            pred=model.predict_pixels(map_t,state)[0].cpu().numpy()

        current=pred
        path.append(tuple(current))

        if np.linalg.norm(current-goal)<5:
            break

    return path


# --------------------------------
# Benchmark
# --------------------------------
def benchmark():

    NUM_MAPS=20

    results={
        "astar":[],
        "rrt":[],
        "rrt_impr":[],
        "rrt_star":[],
        "rrt_star_impr":[],
        "mpnet":[]
    }

    model=MPNet()

    model.load_state_dict(
        torch.load("checkpoints/mpnet_best.pth",
                   map_location="cpu")["model"]
    )

    model.eval()

    for map_id in range(NUM_MAPS):

        grid=np.load(f"data/maps/map_{map_id}.npy")

        start=(1,1)
        goal=(grid.shape[1]-2,grid.shape[0]-2)

        planners={

            "astar":lambda:astar(grid,start,goal),

            "rrt":lambda:rrt(start,goal,grid),

            "rrt_impr":lambda:rrt_impr(start,goal,grid),

            "rrt_star":lambda:rrt_star(start,goal,grid),

            "rrt_star_impr":lambda:rrt_star_impr(start,goal,grid)

        }

        for name,planner in planners.items():

            t0=time.time()

            path=planner()

            dt=time.time()-t0

            if path is not None:

                ok,_=verify_path(path,grid)

            else:

                ok=False

            results[name].append({

                "success":path is not None and ok,

                "length":path_length(path),

                "time":dt

            })


        # -------------------------
        # MPNet
        # -------------------------

        t0=time.time()

        path=run_mpnet(model,grid,start,goal)

        dt=time.time()-t0

        ok,_=verify_path(path,grid)

        results["mpnet"].append({

            "success":ok,

            "length":path_length(path),

            "time":dt

        })


    # --------------------------------
    # Print Results
    # --------------------------------

    print("\n========= BENCHMARK RESULTS =========\n")

    for planner,data in results.items():

        success=[d["success"] for d in data]

        length=[d["length"] for d in data if d["success"]]

        times=[d["time"] for d in data]

        success_rate=np.mean(success)*100

        avg_len=np.mean(length) if length else np.inf

        avg_time=np.mean(times)

        print(f"{planner}")

        print(f"  Success rate : {success_rate:.1f}%")

        print(f"  Avg length   : {avg_len:.2f}")

        print(f"  Avg time     : {avg_time*1000:.2f} ms\n")


if __name__=="__main__":

    benchmark()