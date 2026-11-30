# visualize_paths.py

import os, math, random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from astar     import astar
from rrt       import rrt
from rrt_star  import rrt_star
from collision import verify_path

COLORS = {"A*":"#2196F3","RRT":"#FF9800","RRT*":"#4CAF50"}


def _borders(g): g[0,:]=g[-1,:]=g[:,0]=g[:,-1]=0
def _corners(g,r=6): g[:r,:r]=g[:r,-r:]=g[-r:,:r]=g[-r:,-r:]=0

def sparse(seed=1):
    rng=np.random.default_rng(seed); g=(rng.random((100,100))<0.10).astype(np.int8)
    _borders(g); _corners(g); return g,"Sparse (10%)"

def dense(seed=2):
    rng=np.random.default_rng(seed); g=(rng.random((100,100))<0.28).astype(np.int8)
    _borders(g); _corners(g); return g,"Dense (28%)"

def maze(seed=3):
    rng=random.Random(seed); g=np.zeros((100,100),dtype=np.int8)
    for row in range(12,88,12):
        g[row,:]=1
        for _ in range(2): s=rng.randint(2,88); g[row,s:s+8]=0
    for col in range(20,80,20):
        g[:,col]=1
        for _ in range(2): s=rng.randint(2,88); g[s:s+8,col]=0
    _borders(g); _corners(g); return g,"Maze"

def room_door():
    g=np.zeros((100,100),dtype=np.int8); g[:,50]=1; g[47:53,50]=0
    _borders(g); _corners(g); return g,"Room + Door"

def pillars(seed=5):
    rng=np.random.default_rng(seed); g=np.zeros((100,100),dtype=np.int8)
    for _ in range(35):
        r=rng.integers(6,90); c=rng.integers(6,90)
        g[r:r+int(rng.integers(2,7)),c:c+int(rng.integers(2,7))]=1
    _borders(g); _corners(g); return g,"Pillars"

def cluttered(seed=6):
    rng=np.random.default_rng(seed); g=np.zeros((100,100),dtype=np.int8)
    for _ in range(90):
        r=rng.integers(15,80); c=rng.integers(15,80)
        g[r:r+int(rng.integers(1,5)),c:c+int(rng.integers(1,5))]=1
    _borders(g); _corners(g); return g,"Cluttered"

def real_map(d,mid):
    fp=os.path.join(d,f"map_{mid}.npy")
    if os.path.exists(fp): return np.load(fp).astype(np.int8),f"Real map_{mid}"
    return sparse(seed=99)[0],"Fallback"

def pick(grid, seed=42):
    H,W=grid.shape; rng=random.Random(seed)
    free=[(x,y) for y in range(8,H-8) for x in range(8,W-8) if grid[y,x]==0]
    if len(free)<2: return (8,8),(W-9,H-9)
    for _ in range(2000):
        s=rng.choice(free); g=rng.choice(free)
        if math.hypot(s[0]-g[0],s[1]-g[1])>=40: return s,g
    return free[0],free[-1]

def draw(ax, grid, start, goal, paths, title):
    H,W=grid.shape
    ax.imshow(grid,cmap=ListedColormap(["#F5F5F5","#2C2C2C"]),
              origin="upper",extent=[0,W,H,0],aspect="equal",zorder=1)
    for name,path in paths.items():
        if path is None: continue
        xs=[p[0] for p in path]; ys=[p[1] for p in path]
        ok,_=verify_path(path,grid)
        ax.plot(xs,ys,color=COLORS[name],linewidth=2.2,alpha=0.9,zorder=3,
                label=f"{name} {'✓' if ok else '✗'} {len(path)}pts")
    ax.scatter(*start,color="#00E676",s=130,zorder=6,marker="o",edgecolors="white",linewidths=1.5)
    ax.scatter(*goal, color="#FF1744",s=130,zorder=6,marker="*",edgecolors="white",linewidths=1.5)
    ax.text(start[0]+1.5,start[1]-2,"S",color="#00E676",fontsize=8,fontweight="bold",zorder=7)
    ax.text(goal[0]+1.5, goal[1]-2, "G",color="#FF1744",fontsize=8,fontweight="bold",zorder=7)
    ax.set_title(title,fontsize=9,fontweight="bold",pad=5)
    ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
    ax.legend(loc="lower right",fontsize=6.5,framealpha=0.88,
              edgecolor="gray",handlelength=1.2,labelspacing=0.25)

def main():
    maps_dir="data/maps"
    maps=[sparse(),dense(),maze(),room_door(),pillars(),cluttered(),
          real_map(maps_dir,0),real_map(maps_dir,100),real_map(maps_dir,500)]
    cols=3; rows=math.ceil(len(maps)/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(cols*6,rows*6))
    axes=axes.flatten()
    for i,(grid,title) in enumerate(maps):
        start,goal=pick(grid,seed=42+i)
        print(f"\n{title}  S={start} G={goal}")
        paths={"A*":astar(grid,start,goal),
               "RRT":rrt(start,goal,grid),
               "RRT*":rrt_star(start,goal,grid)}
        for name,path in paths.items():
            if path is None: print(f"  {name}: ✗ no path")
            else:
                ok,_=verify_path(path,grid)
                L=sum(math.hypot(path[k][0]-path[k-1][0],path[k][1]-path[k-1][1]) for k in range(1,len(path)))
                print(f"  {name}: {'✓' if ok else '✗'} pts={len(path)} len={L:.1f}px")
        draw(axes[i],grid,start,goal,paths,title)
    for j in range(len(maps),len(axes)): axes[j].axis("off")
    patches=[mpatches.Patch(color="#2C2C2C",label="Obstacle"),
             mpatches.Patch(color="#F5F5F5",label="Free"),
             mpatches.Patch(color="#00E676",label="Start"),
             mpatches.Patch(color="#FF1744",label="Goal"),
             mpatches.Patch(color=COLORS["A*"],label="A*"),
             mpatches.Patch(color=COLORS["RRT"],label="RRT"),
             mpatches.Patch(color=COLORS["RRT*"],label="RRT*")]
    fig.legend(handles=patches,loc="lower center",ncol=7,fontsize=10,
               frameon=True,bbox_to_anchor=(0.5,-0.02))
    plt.suptitle("Path Comparison — A* vs RRT vs RRT* (BiDirectional)\n✓ = zero collisions verified",
                 fontsize=13,fontweight="bold",y=1.01)
    plt.tight_layout(pad=1.5)
    plt.savefig("path_visualization.png",dpi=150,bbox_inches="tight")
    plt.show()
    print("\nSaved: path_visualization.png")

if __name__=="__main__":
    main()
