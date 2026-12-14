from style import *
from cubism_core import DATA
import json, numpy as np
from itertools import combinations
from matplotlib.patches import Polygon
from cubism_core import support_cubical, support_organisation
P=json.load(open(DATA / "fig2_pair.json")); A,B=P["A"],P["B"]; R=5
# --- exact checks: the figure is only drawn if the mathematics holds ---
from cubism_core import cube_polynomial, grade_poly, grade_poly_shifted, total_pairwise_distance, total_distance_from_margins
site_counts=lambda S:[sum(x>>i&1 for x in S) for i in range(R)]
assert grade_poly(A)==grade_poly(B)==[1,5,4,1], "grade composition must match"
assert site_counts(A)==site_counts(B)==[2,4,4,2,4], "site frequencies must match"
assert total_pairwise_distance(A,R)==total_pairwise_distance(B,R)==total_distance_from_margins(A,R)==120
assert cube_polynomial(A,R)==grade_poly_shifted(A)==[11,16,7,1], "downward-closed A attains the face bound"
cB=cube_polynomial(B,R); bound=grade_poly_shifted(B)
assert all(c<=b for c,b in zip(cB+[0]*len(bound),bound)) and cB!=bound, "B lies strictly below the bound"
assert support_cubical(A,R)["daisy_closed"]==1 and support_organisation(A,R)["isometric"]==1
assert support_cubical(B,R)["daisy_closed"]==0 and support_organisation(B,R)["isometric"]==0
pc=lambda x: bin(x).count("1")
lab=lambda x: "".join(str(i+1) for i in range(R) if x>>i&1) or "∅"
allstates=sorted(set(A)|set(B)|{int("01010"[::-1],2),int("00110"[::-1],2)},key=lambda x:(pc(x),x))
def layout(S):
    rows={}
    for x in sorted(S,key=lambda x:(pc(x),sum(i*(x>>i&1) for i in range(R))/max(1,pc(x)),x)): rows.setdefault(pc(x),[]).append(x)
    P={}
    for k,r in rows.items():
        for j,x in enumerate(r): P[x]=np.array([(j-(len(r)-1)/2)*1.0,k*1.25])
    return P
def drawS(ax,S,title,ghost=(),path=None):
    S=set(S); Pp=layout(S|set(ghost))
    for x in S:
        for i,j in combinations(range(R),2):
            if x>>i&1 or x>>j&1: continue
            cyc=[x,x|1<<i,x|1<<i|1<<j,x|1<<j]
            if all(c in S for c in cyc): ax.add_patch(Polygon([Pp[c] for c in cyc],closed=True,fc=TEALL,ec="none",alpha=0.55,zorder=0))
    pe=set()
    if path: pe={frozenset(e) for e in zip(path,path[1:])}
    for x in S|set(ghost):
        for i in range(R):
            y=x|1<<i
            if y!=x and y in S|set(ghost):
                both=x in S and y in S; e=frozenset((x,y))
                if e in pe: ax.plot(*zip(Pp[x],Pp[y]),color=COR,lw=2.4,zorder=2)
                elif both: ax.plot(*zip(Pp[x],Pp[y]),color=PUR,lw=1.1,zorder=1)
                else: ax.plot(*zip(Pp[x],Pp[y]),color=GRY,lw=0.8,ls=(0,(2,2)),zorder=1)
    for x in S|set(ghost):
        on=x in S
        ax.scatter(*Pp[x],s=170,c=PUR if on else "white",edgecolors=PUR if on else GRY,linewidths=0.9,zorder=3)
        ax.text(*Pp[x],lab(x),ha="center",va="center",fontsize=6.2,color="white" if on else GRY,zorder=4)
    xs=[p[0] for p in Pp.values()]; ax.set_xlim(min(xs)-1.1,max(xs)+0.8); ax.set_ylim(-0.6,3*1.25+0.6); ax.axis("off")
    for k in range(4): ax.text(min(xs)-1.05,k*1.25,f"k={k}",fontsize=6,color=GRY,va="center")
    c=support_cubical(sorted(S),R); o=support_organisation(sorted(S),R)
    ax.set_title(title,fontsize=8.5,loc="left",pad=2)
    ax.text(0.5,-0.04,f"$C_S(t)$ = 11 + {int(round(o['edges_per_state']*11))}t + {c['squares']}t$^2$"+(f" + {c['cubes']}t$^3$" if c['cubes'] else "")+
            f"\nisometric: {'yes' if o['isometric']==1 else 'no'};  downward closed: {'yes' if c['daisy_closed']==1 else 'no'}",transform=ax.transAxes,ha="center",va="top",fontsize=6.8)
fig=plt.figure(figsize=(7.2,8.4))
gs=fig.add_gridspec(3,4,height_ratios=[1.35,0.95,1.05],hspace=0.85,wspace=0.45,top=0.95,bottom=0.1)
axA=fig.add_subplot(gs[0,0:2]); axB=fig.add_subplot(gs[0,2:4])
drawS(axA,A,"Collection A")
x4=1<<3; x234=(1<<1)|(1<<2)|(1<<3)
path=[x4,0,1<<1,(1<<1)|(1<<2),x234]
drawS(axB,B,"Collection B",ghost=[(1<<1)|(1<<3),(1<<2)|(1<<3)],path=path)
axA.text(-0.1,1.03,"a",transform=axA.transAxes,fontsize=11,fontweight="bold")
fig.text(0.5,0.638,"Identical composition:  grades k = 0,1,2,3 : 1, 5, 4, 1 states;   sites 1–5 modified in 2, 4, 4, 2, 4 states;   total pairwise Hamming distance 120",ha="center",fontsize=6.9,color=INK)
# b: cube polynomial vs bound
ax=fig.add_subplot(gs[1,0:2]); ax.text(-0.18,1.08,"b",transform=ax.transAxes,fontsize=11,fontweight="bold")
cA=[11,16,7,1]; cB=[11,14,4,0]; bound=[11,16,7,1]
x=np.arange(4); w=0.27
ax.bar(x-w,bound,w,color="white",edgecolor=INK,lw=0.8,label=r"bound $[t^m]P_S(1+t)$")
ax.bar(x,cA,w,color=PUR,label="A (downward closed)"); ax.bar(x+w,cB,w,color=GRY,label="B")
for xi,(a,b) in enumerate(zip(cA,cB)): ax.text(xi,a+0.4,a,ha="center",fontsize=6,color=PUR); ax.text(xi+w,b+0.4,b,ha="center",fontsize=6,color=GRY)
ax.set_xticks(x,["vertices\n$m$=0","edges\n$m$=1","squares\n$m$=2","cubes\n$m$=3"],fontsize=6.5); ax.set_ylabel("Complete $m$-faces, $c_m(S)$")
ax.legend(frameon=False,fontsize=6,loc="upper right",title=r"$P_S(z)=1+5z+4z^2+z^3$",title_fontsize=6.3); ax.set_title("Dimensional composition",fontsize=8.5,pad=4)
ax.set_ylim(0,21)
# c: distance
ax=fig.add_subplot(gs[1,2:4]); ax.text(-0.14,1.08,"c",transform=ax.transAxes,fontsize=11,fontweight="bold"); ax.axis("off")
ax.set_title("Distance in B: sites {4} to {2,3,4}",fontsize=8.5,pad=4)
ax.text(0.02,0.82,r"native: $d_H=2$; interval contains {2,4} and {3,4}",fontsize=7,transform=ax.transAxes)
ax.text(0.02,0.64,r"both intermediates unobserved (open vertices in a)",fontsize=7,transform=ax.transAxes,color=GRY)
ax.text(0.02,0.46,r"shortest path through B: $d_S=4$",fontsize=7,transform=ax.transAxes,color=COR)
ax.text(0.02,0.30,"4 → ∅ → 2 → 23 → 234  (coral in a)",fontsize=7,transform=ax.transAxes,color=COR)
ax.text(0.02,0.10,r"$\tau=d_S/d_H=2$: connected but not isometric",fontsize=7,transform=ax.transAxes)
# d: weighted square, multilinear extension
gx=np.linspace(0,1,25); X,Y=np.meshgrid(gx,gx)
for col,(w00,w10,w01,w11,t) in enumerate([(40,30,25,15,"Additive weights"),(40,30,25,35,"Non-additive weights")]):
    ax=fig.add_subplot(gs[2,col*2:col*2+2],projection="3d")
    a=w00; b=w10-w00; c=w01-w00; d=w11-w10-w01+w00
    Z=a+b*X+c*Y+d*X*Y
    ax.plot_surface(X,Y,Z,cmap=matplotlib.colors.LinearSegmentedColormap.from_list("p",[PURL,PUR]),alpha=0.85,linewidth=0,antialiased=True)
    for (xx,yy,zz,l) in [(0,0,w00,"∅"),(1,0,w10,"2"),(0,1,w01,"3"),(1,1,w11,"23")]:
        ax.scatter(xx,yy,zz,color=INK,s=10); ax.text(xx+(0.12 if xx else -0.12),yy+(0.08 if yy else -0.08),zz+4,f"{l}: {zz}",fontsize=6,ha="center")
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_zticks([]); ax.set_zlim(0,48); ax.set_zlabel("weight",fontsize=6,labelpad=-12)
    ax.set_xlabel("site 2",fontsize=6,labelpad=-8); ax.set_ylabel("site 3",fontsize=6,labelpad=-8); ax.tick_params(labelsize=5.5,pad=-3)
    ax.view_init(elev=24,azim=-58)
    ax.set_title(f"{t}: $\\Delta_{{23}}w={d:+d}$".replace("+0$","0$"),fontsize=8,pad=0)
    if col==0: ax.text2D(-0.22,1.02,"d",transform=ax.transAxes,fontsize=11,fontweight="bold")
fig.text(0.5,0.012,"Hypothetical collections in $Q_5$. (a) Filled vertices observed; open vertices are the unobserved intermediates of the pair in (c); shaded: complete squares.\n"
         "(b) Every collection satisfies $c_m(S)\\leq[t^m]P_S(1+t)$, with equality for all $m$ iff downward closed. (d) The complete face {∅, 2, 3, 23} of A carrying two weightings;\n"
         "surfaces are the unique multilinear extensions, whose twist is the mixed difference $w_{11}-w_{10}-w_{01}+w_{00}$.",ha="center",fontsize=6.2,color="#444441")
save(fig,"configurational_weighted_shape")
