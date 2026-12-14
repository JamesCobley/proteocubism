from style import *
from cubism_core import DATA
import numpy as np
from itertools import combinations
from matplotlib.patches import Polygon
def pos3(x):
    k=bin(x).count("1")
    order={0:[0],1:[1,2,4],2:[3,5,6],3:[7]}[k]
    i=order.index(x); xs={1:[0],3:[-1.2,0,1.2]}[len(order)]
    return np.array([xs[i],k*1.0])
lab=lambda x: format(x,"03b")[::-1]
def draw(ax,S,title,note,R=3):
    S=set(S)
    for x in range(8):
        for i in range(R):
            y=x|1<<i
            if y!=x:
                p,q=pos3(x),pos3(y); on=x in S and y in S
                ax.plot([p[0],q[0]],[p[1],q[1]],color=PUR if on else GRYL,lw=1.6 if on else 0.6,zorder=1,ls="-" if on else (0,(2,2)))
    for x in range(8):
        for i,j in combinations(range(R),2):
            if x>>i&1 or x>>j&1: continue
            cyc=[x,x|1<<i,x|1<<i|1<<j,x|1<<j]
            if all(c in S for c in cyc):
                ax.add_patch(Polygon([pos3(c) for c in cyc],closed=True,fc=TEALL,ec="none",alpha=0.75,zorder=0))
    for x in range(8):
        p=pos3(x); on=x in S
        ax.scatter(*p,s=150,c=PUR if on else "white",edgecolors=PUR if on else GRY,linewidths=0.8,zorder=3)
        ax.text(p[0],p[1],lab(x),ha="center",va="center",fontsize=5.3,color="white" if on else GRY,zorder=4)
    ax.set_xlim(-1.8,1.8); ax.set_ylim(-0.45,3.45); ax.axis("off")
    ax.set_title(title,fontsize=8.2,pad=2)
    ax.text(0,-0.62,note,ha="center",va="top",fontsize=6.6,transform=ax.transData)
fig,axs=plt.subplots(1,4,figsize=(7.2,3.1))
draw(axs[0],range(8),"Native cube $Q_3$","8 vertices, 12 edges,\n6 squares, 1 cube\n$F_{Q_3}(t)=(2+t)^3$")
draw(axs[1],[0,1,2,4,3,6],"Daisy cube","$D(\\{110,011\\})$, downward closed\n$\\Rightarrow$ isometric, contractible\n$\\beta_0=1,\\ \\beta_1=0$")
draw(axs[2],[1,2,4,3,5,6],"Isometric with a hole","6-cycle $Q_3\\setminus\\{000,111\\}$:\nisometric, no square filled\n$\\beta_0=1,\\ \\beta_1=1$")
draw(axs[3],[1,3,7,6,4],"Connected, not isometric","100 to 001: $d_H=2$, $d_S=4$\n$\\tau=2$; no shortest path\nis admissible")
for a,l in zip(axs,"abcd"): panel(a,l)
for a in axs: a.text(1.75,0,"k = 0",fontsize=6,color=GRY,ha="right"); a.text(1.75,3,"k = 3",fontsize=6,color=GRY,ha="right")
fig.text(0.5,-0.13,"Filled vertices: observed configurations. Solid edges: Hamming-1 relations within the support. Shaded squares: complete 2-faces (cells of $K(S)$).\nDashed edges and open vertices: native relations and configurations not in the support. Bit order: sites 1, 2, 3.",ha="center",fontsize=6.6,color="#444441")
save(fig,"cubical_anatomy")
