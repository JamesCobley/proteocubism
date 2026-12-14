from style import *
from cubism_core import DATA
import numpy as np
from itertools import combinations
from math import comb, factorial
from matplotlib.patches import Polygon
R=5; V=list(range(32)); pc=lambda x: bin(x).count("1")
from cubism_core import cube_polynomial, betti, total_pairwise_distance
assert cube_polynomial(V,R)==[2**(R-m)*comb(R,m) for m in range(R+1)], "faces of Q5 = coefficients of (2+t)^5"
assert total_pairwise_distance(V,R)==R*16*16==1280
assert betti(V,R)[0][0]==1 and sum(betti(V,R)[0][1:])==0, "Q5 is contractible"
lab=lambda x: "".join(str(i+1) for i in range(R) if x>>i&1) or "∅"
rows={k:sorted([x for x in V if pc(x)==k],key=lambda x:[i for i in range(R) if x>>i&1]) for k in range(R+1)}
P={}
for k,r in rows.items():
    for j,x in enumerate(r): P[x]=np.array([(j-(len(r)-1)/2)*1.0,k*1.6])
E=[(x,x|1<<i) for x in V for i in range(R) if not x>>i&1]
def hasse(ax,vcol=None,ecol=None,elw=None,faces=(),labels=True,vs=46,fs=4.3):
    for f in faces:
        pts,col=f
        ax.add_patch(Polygon([P[p] for p in pts],closed=True,fc=col,ec="none",alpha=0.45,zorder=0))
    for a,b in E:
        c=(ecol or {}).get((a,b),GRYL); w=(elw or {}).get((a,b),0.4)
        ax.plot(*zip(P[a],P[b]),color=c,lw=w,zorder=1 if c==GRYL else 2)
    for x in V:
        c=(vcol or {}).get(x,"white")
        ax.scatter(*P[x],s=vs,c=c,edgecolors=PUR if c=="white" else c,linewidths=0.6,zorder=3)
        if labels: ax.text(*P[x],lab(x),ha="center",va="center",fontsize=fs if len(lab(x))<4 else fs*0.8,color=PUR if c=="white" else "white",zorder=4)
    ax.set_xlim(-5.4,5.4); ax.set_ylim(-0.9,5*1.6+0.9); ax.axis("off")
def L(ax,l,x=-0.02,y=1.02): ax.text(x,y,l,transform=ax.transAxes,fontsize=11,fontweight="bold")
fig=plt.figure(figsize=(7.2,10.4))
gs=fig.add_gridspec(4,4,height_ratios=[1.25,0.8,1.2,1.05],hspace=0.45,wspace=0.25,top=0.97,bottom=0.06)
# a: Hasse with grades
ax=fig.add_subplot(gs[0,0:3]); hasse(ax,vcol={x:PUR for x in V},vs=105,fs=4.6); L(ax,"a",x=-0.04,y=1.06)
for k in range(R+1): ax.text(-6.9,k*1.6,f"k={k}: {comb(5,k)}",fontsize=6.5,va="center",ha="left",color=INK)
ax.set_xlim(-7.0,5.4)
ax.set_title(r"$Q_5$: 32 ModForms in 6 grades, $(1+t)^5$",fontsize=8.5,loc="center")
# b: face counts
ax=fig.add_subplot(gs[0,3]); L(ax,"b",x=-0.75,y=1.06)
f=[2**(R-m)*comb(R,m) for m in range(R+1)]
ax.barh(range(R+1),f,color=TEAL,height=0.6)
for m,v in enumerate(f): ax.text(v+2,m,str(v),va="center",fontsize=6.5)
ax.set_yticks(range(R+1),["vertices","edges","squares","cubes","4-cubes","5-cube"],fontsize=6.5); ax.invert_yaxis()
ax.set_xlim(0,105); ax.set_xlabel("number of faces",fontsize=7); ax.set_title(r"faces: $(2+t)^5$"+"\n"+r"$2^{5-m}\binom{5}{m}$",fontsize=8)
# c: faces highlighted
ex=[("edge (m=1)",0b00001,[1]),("square (m=2)",0b00000,[0,1]),("cube (m=3)",0b00010,[0,2,3]),("4-cube (m=4)",0b00000,[0,1,2,3])]
for j,(t,base,J) in enumerate(ex):
    ax=fig.add_subplot(gs[1,j])
    m=sum(1<<i for i in J); face=[base|s for s in range(32) if (s&~m)==0]
    fe={(a,b):COR for a,b in E if a in face and b in face}
    hasse(ax,vcol={x:COR for x in face},ecol=fe,elw={e:1.4 for e in fe},labels=False,vs=14)
    fixed=[i for i in range(R) if i not in J]
    ax.set_title(t+f"\n{2**len(J)} ModForms; "+("site " if len(fixed)==1 else "sites ")+",".join(str(i+1) for i in fixed)+" fixed",fontsize=6.6)
    if j==0: L(ax,"c",x=-0.05,y=1.12)
# d: recursion split on site 5
ax=fig.add_subplot(gs[2,0:2]); L(ax,"d",x=-0.04,y=1.12)
vc={x:(PUR if not x>>4&1 else TEAL) for x in V}
ec={}; lw={}
for a,b in E:
    if (a^b)==16: ec[(a,b)]=COR; lw[(a,b)]=1.2
    elif not a>>4&1 and not b>>4&1: ec[(a,b)]=PURL; lw[(a,b)]=0.6
    elif a>>4&1 and b>>4&1: ec[(a,b)]=TEALL; lw[(a,b)]=0.6
hasse(ax,vcol=vc,ecol=ec,elw=lw,labels=False,vs=22)
ax.set_title("Recursion: $Q_5$ = two copies of $Q_4$ (site 5 = 0, 1)\njoined by a perfect matching (16 coral edges)",fontsize=7.5)
# e: interval & geodesics
ax=fig.add_subplot(gs[2,2:4]); L(ax,"e",x=-0.04,y=1.12)
x0=0b00001; x1=0b01111; diff=x0^x1; I=[x0|s for s in range(32) if (s&~diff)==0]
ge={(a,b):COR for a,b in E if a in I and b in I}
hasse(ax,vcol={x:(INK if x in (x0,x1) else COR) for x in I},ecol=ge,elw={e:1.4 for e in ge},labels=False,vs=22)
for x in (x0,x1): ax.text(P[x][0]+(0.5 if x==x0 else -0.45),P[x][1]+(-0.55 if x==x0 else 0.45),"{"+",".join(lab(x))+"}",fontsize=7,ha="left" if x==x0 else "right",va="bottom",color=INK,fontweight="bold")
ax.set_title(f"Interval between {{1}} and {{1,2,3,4}}: $d_H$=3\n$2^3$=8 ModForms, 3! = {factorial(3)} geodesics",fontsize=7.5)
# f: adjacency matrix
ax=fig.add_subplot(gs[3,0:2]); L(ax,"f",x=-0.25,y=1.08)
A=np.array([[1 if pc(a^b)==1 else 0 for b in V] for a in V])
ax.imshow(A,cmap=matplotlib.colors.ListedColormap(["white",PUR]),interpolation="nearest")
for lvl,(n,w) in enumerate([(16,1.1),(8,0.7),(4,0.45)]):
    for s in range(n,32,n):
        ax.axhline(s-0.5,color=INK,lw=w); ax.axvline(s-0.5,color=INK,lw=w)
ax.set_xticks([]); ax.set_yticks([]); ax.set_title(r"Adjacency $A_5$ (binary order): blocks $A_4$, $I$, $I$, $A_4$",fontsize=7.5)
for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.6)
# g: summary table
ax=fig.add_subplot(gs[3,2:4]); ax.axis("off"); L(ax,"g",x=-0.08,y=1.08)
rowsT=[("ModForms",r"$2^5=32$"),("grades",r"$k=0..5$: 1, 5, 10, 10, 5, 1"),("edges",r"$5\cdot2^4=80$"),
       ("squares / cubes",r"80 / 40"),("4-cubes / 5-cube","10 / 1"),("diameter","5 (∅ to 12345)"),
       ("geodesics at distance d",r"$d!$"),("total pairwise distance",r"$5\cdot16\cdot16=1280$"),
       ("factorisation","K₂ □ K₂ □ K₂ □ K₂ □ K₂")]
for i,(a,b) in enumerate(rowsT):
    ax.text(0.0,0.95-i*0.105,a,fontsize=7,color=INK,transform=ax.transAxes)
    ax.text(0.5,0.95-i*0.105,b,fontsize=7,color=INK,transform=ax.transAxes)
ax.set_title("Exact invariants of $Q_5$",fontsize=8,loc="left",x=0.04)
fig.text(0.5,0.01,"Supplementary Figure. The modal hypercube for R = 5. Vertices labelled by modified sites; ∅ = unmodified. (c) Faces fix the states of 5 − m sites;\n"
         "highlighted faces are examples. (d) Purple and teal: the two Q$_4$ faces; coral: the matching along site 5. (f) Lines mark the first three levels of the recursion.",ha="center",fontsize=6.2,color="#444441")
save(fig,"q5_anatomy")
