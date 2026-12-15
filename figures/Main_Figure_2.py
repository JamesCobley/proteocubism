"""Figure 2 — configurational and weighted ModForm shapes.
Run after the existing cubism_core imports and plotting setup (palette, save()).
All graph and face assertions are checked before drawing.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from itertools import combinations
from collections import deque
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

R = 5
A = [0, 1, 2, 4, 6, 8, 9, 16, 18, 20, 22]
B = [0, 1, 2, 4, 6, 8, 14, 16, 17, 18, 20]
pc = lambda x: int(x).bit_count()
lab = lambda x: ''.join(str(i+1) for i in range(R) if x >> i & 1) or '∅'
site_counts = lambda S: [sum(x >> i & 1 for x in S) for i in range(R)]

def submasks(x):
    s = x
    while True:
        yield s
        if s == 0: break
        s = (s-1) & x

def daisy_interior(S):
    S = set(S)
    return {x for x in S if all(y in S for y in submasks(x))}

def independent_faces(S):
    S = set(S)
    return [sum(all((x | s) in S for s in submasks(T))
                for x in S for J in combinations(range(R), m)
                for T in [sum(1 << i for i in J)] if not x & T)
            for m in range(R+1)]

def distances(S, start):
    S = set(S); d = {start: 0}; queue = deque([start])
    while queue:
        x = queue.popleft()
        for i in range(R):
            y = x ^ (1 << i)
            if y in S and y not in d:
                d[y] = d[x]+1; queue.append(y)
    return d

assert grade_poly(A) == grade_poly(B) == [1,5,4,1]
assert site_counts(A) == site_counts(B) == [2,4,4,2,4]
assert total_pairwise_distance(A,R) == total_pairwise_distance(B,R) == total_distance_from_margins(A,R) == 120
bound = grade_poly_shifted(A)
cA, cB = independent_faces(A), independent_faces(B)
assert cA == [11,16,7,1,0,0] and cB == [11,14,4,0,0,0]
assert cube_polynomial(A,R) == [11,16,7,1] == bound == grade_poly_shifted(B)
assert cube_polynomial(B,R) == [11,14,4]
assert all(c <= b for c,b in zip(cB,bound))
DA, DB = daisy_interior(A), daisy_interior(B)
assert DA == set(A) and DB == set(B)-{14}
assert independent_faces(DB) == [10,13,4,0,0,0]
assert support_cubical(A,R)['daisy_closed'] == 1 and support_organisation(A,R)['isometric'] == 1
assert support_cubical(B,R)['daisy_closed'] == 0 and support_organisation(B,R)['isometric'] == 0
bad = {}
for name,S in [('A',A),('B',B)]:
    D = {x:distances(S,x) for x in S}
    assert all(len(d)==len(S) for d in D.values())
    bad[name] = [(x,y) for x,y in combinations(S,2) if D[x][y]!=pc(x^y)]
assert bad == {'A':[], 'B':[(8,14)]}, bad
x4, x234 = 8,14
ghosts = [10,12]
path = [8,0,2,6,14]
assert all(x in B for x in path) and all(pc(x^y)==1 for x,y in zip(path,path[1:]))
assert distances(B,x4)[x234] == len(path)-1 == 4
assert pc(x4^x234)==2 and set(ghosts).isdisjoint(B)
assert {x for x in range(2**R) if pc(x^x4)+pc(x^x234)==2} == {8,10,12,14}

# Same support, total abundance and both marginals; only joint weights change.
W = [(40,30,20,10),(45,25,15,15)]  # order: ∅,2,3,23
mixed = lambda w: w[3]-w[1]-w[2]+w[0]
assert [mixed(w) for w in W] == [0,20]
assert all(sum(w)==100 and w[1]+w[3]==40 and w[2]+w[3]==30 for w in W)
assert {0,2,4,6}.issubset(A)

# Preserve the original graded layout and palette.
def layout(S):
    rows={}
    for x in sorted(S,key=lambda x:(pc(x),sum(i*(x>>i&1) for i in range(R))/max(1,pc(x)),x)):
        rows.setdefault(pc(x),[]).append(x)
    return {x:np.array([(j-(len(r)-1)/2),k*1.25]) for k,r in rows.items() for j,x in enumerate(r)}

def drawS(ax,S,title,ghost=(),path=None,changed=(),interior=None):
    S=set(S); G=set(ghost); P=layout(S|G)
    for x in sorted(S):
        for i,j in combinations(range(R),2):
            if x & ((1<<i)|(1<<j)): continue
            cyc=[x,x|1<<i,x|1<<i|1<<j,x|1<<j]
            if all(c in S for c in cyc):
                ax.add_patch(Polygon([P[c] for c in cyc],closed=True,fc=TEALL,ec='none',alpha=.40,zorder=0))
    pe={frozenset(e) for e in zip(path,path[1:])} if path else set()
    for x in sorted(S|G):
        for i in range(R):
            y=x|1<<i
            if y==x or y not in S|G: continue
            both=x in S and y in S; e=frozenset((x,y))
            if e in pe: ax.plot(*zip(P[x],P[y]),color=COR,lw=2.1,zorder=2)
            elif both: ax.plot(*zip(P[x],P[y]),color=PUR,lw=1.05,zorder=1)
            else: ax.plot(*zip(P[x],P[y]),color=GRY,lw=.8,ls=(0,(2,2)),zorder=1)
    for x in sorted(S|G):
        on=x in S
        # Coral outline marks exchanged identities, not daisy membership.
        if x in changed:
            ax.scatter(*P[x],s=234,facecolors='none',edgecolors=COR,linewidths=1.25,zorder=3)
        fill=PUR if on else 'white'
        if on and interior is not None and x not in interior: fill=INK
        ax.scatter(*P[x],s=170,c=fill,edgecolors=PUR if on else GRY,linewidths=.75,zorder=4)
        ax.text(*P[x],lab(x),ha='center',va='center',fontsize=6.2,color='white' if on else GRY,zorder=5)
    xs=[p[0] for p in P.values()]; ax.set_xlim(min(xs)-1.0,max(xs)+.65); ax.set_ylim(-.35,4.15); ax.axis('off')
    for k in range(4): ax.text(min(xs)-.95,k*1.25,f'$k={k}$',fontsize=6,color=GRY,va='center')
    ax.set_title(title,fontsize=8.5,loc='left',pad=2)
    pol = r'$C_A(t)=11+16t+7t^2+t^3$' if S==set(A) else r'$C_B(t)=11+14t+4t^2$'
    stat = 'Isometric; downward closed' if S==set(A) else '54/55 native distances preserved'
    ax.text(.5,-.025,pol+'\n'+stat,transform=ax.transAxes,ha='center',va='top',fontsize=7)

def letter(ax,l): ax.text(-.10,1.06,l,transform=ax.transAxes,fontsize=11,fontweight='bold',va='top')

fig=plt.figure(figsize=(7.2,8.8))
gs=fig.add_gridspec(6,4,height_ratios=[2.65,.70,2.25,.48,2.45,1.1],hspace=.38,wspace=.65,top=.955,bottom=.045,left=.09,right=.97)
# a — matched composition, changed identities, daisy interior.
axA=fig.add_subplot(gs[0,:2]); axB=fig.add_subplot(gs[0,2:])
drawS(axA,A,'Collection A',changed=set(A)-set(B),interior=DA)
drawS(axB,B,'Collection B',ghost=ghosts,path=path,changed=set(B)-set(A),interior=DB)
letter(axA,'a')
ax=fig.add_subplot(gs[1,:]); ax.axis('off')
ax.text(.5,.83,'Identical composition: 11 ModForms; grades 0–3: 1, 5, 4, 1',ha='center',fontsize=7,transform=ax.transAxes)
ax.text(.5,.52,'Site counts: 2, 4, 4, 2, 4; total pairwise Hamming distance: 120',ha='center',fontsize=7,transform=ax.transAxes)
ax.text(.5,.16,r'Coral rings: exchanged identities; dark vertex: outside $D(B)$ (10 of 11 in the daisy interior)',ha='center',fontsize=6.5,transform=ax.transAxes)
# b — dimensional composition and bound.
ax=fig.add_subplot(gs[2,:2]); letter(ax,'b')
x=np.arange(4); bw=.26
ax.bar(x-bw,bound,bw,color='white',edgecolor=INK,lw=.8,label=r'Bound $[t^m]P_S(1+t)$')
ax.bar(x,cA[:4],bw,color=PUR,label='A (downward closed)')
ax.bar(x+bw,cB[:4],bw,color=GRY,label='B')
for xi,(a,b) in enumerate(zip(cA,cB)):
    if xi>=4: break
    ax.text(xi,a+.35,str(a),ha='center',fontsize=6,color=PUR)
    ax.text(xi+bw,b+.35,str(b),ha='center',fontsize=6,color=GRY)
ax.set_xticks(x,['vertices\n$m=0$','edges\n$m=1$','squares\n$m=2$','cubes\n$m=3$'],fontsize=6.3)
ax.set_ylabel(r'Complete $m$-faces, $c_m(S)$',fontsize=7)
ax.set_ylim(0,23); ax.set_title('Dimensional composition',fontsize=8.5,pad=5)
ax.legend(frameon=False,fontsize=6,loc='upper right',title=r'$P_S(z)=1+5z+4z^2+z^3$',title_fontsize=6.2)
ax.spines[['top','right']].set_visible(False)
# c — modal interval compared with actual observed path.
ax=fig.add_subplot(gs[2,2:]); letter(ax,'c'); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.set_title('Native versus observed distance',fontsize=8.5,pad=5)
ax.text(.24,.91,'Modal interval',ha='center',fontsize=7)
ax.text(.76,.91,'Observed geodesic',ha='center',fontsize=7)
P={8:(.24,.19),10:(.09,.48),12:(.39,.48),14:(.24,.77)}
for a,b in [(8,10),(8,12),(10,14),(12,14)]: ax.plot(*zip(P[a],P[b]),color=GRY,lw=1.2,ls=(0,(3,3)))
for state,(xx,yy) in P.items():
    on=state in B
    ax.scatter(xx,yy,s=150,c=PUR if on else 'white',edgecolors=PUR if on else GRY,zorder=3)
    ax.text(xx,yy,lab(state),ha='center',va='center',color='white' if on else GRY,fontsize=6.2,zorder=4)
P2={s:(.73+(.10 if j%2 else 0),.19+j*.145) for j,s in enumerate(path)}
for a,b in zip(path,path[1:]): ax.plot(*zip(P2[a],P2[b]),color=COR,lw=2)
for state,(xx,yy) in P2.items():
    ax.scatter(xx,yy,s=150,c=PUR,edgecolors='white',linewidths=.5,zorder=3)
    ax.text(xx,yy,lab(state),ha='center',va='center',color='white',fontsize=6.2,zorder=4)
ax.text(.24,.055,r'$d_H=2$',ha='center',fontsize=8)
ax.text(.78,.055,r'$d_S=4$',ha='center',fontsize=8,color=COR)
ax.plot([.51,.51],[.13,.85],color=GRY,lw=.5,alpha=.5)
ax=fig.add_subplot(gs[3,:]); ax.axis('off')
ax.text(.25,.67,r'$C_S(t)=P_S(1+t)\ \Longleftrightarrow\ S=\downarrow S$',ha='center',fontsize=7.5,transform=ax.transAxes)
ax.text(.25,.17,'Equality at every dimension iff downward closed',ha='center',fontsize=6.3,transform=ax.transAxes)
ax.text(.76,.67,r'$\tau=d_S/d_H=2$',ha='center',fontsize=8,transform=ax.transAxes,color=COR)
ax.text(.76,.17,'Connected, but not isometric',ha='center',fontsize=6.5,transform=ax.transAxes)
# d — same occupancies, different weighted shape, shared colour and z scales.
grid=np.linspace(0,1,35); X,Y=np.meshgrid(grid,grid)
cmap=matplotlib.colors.LinearSegmentedColormap.from_list('weighted_purple',[PURL,PUR]); norm=Normalize(0,50)
for col,weights in enumerate(W):
    ax=fig.add_subplot(gs[4,col*2:col*2+2],projection='3d')
    w00,w10,w01,w11=weights; delta=mixed(weights)
    Z=w00+(w10-w00)*X+(w01-w00)*Y+delta*X*Y
    ax.plot_surface(X,Y,Z,cmap=cmap,norm=norm,alpha=.88,linewidth=0,antialiased=True)
    for xx,yy,zz,l in [(0,0,w00,'∅'),(1,0,w10,'2'),(0,1,w01,'3'),(1,1,w11,'23')]:
        ax.scatter(xx,yy,zz,color=INK,s=12,depthshade=False)
        ax.text(xx+(.07 if xx else -.07),yy+(.04 if yy else -.04),zz+3,f'{l}: {zz}',fontsize=6,ha='center')
    ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_zticks([0,25,50]); ax.set_zlim(0,50)
    ax.set_zlabel('Weight (%)',fontsize=6,labelpad=-1)
    ax.set_xlabel('Site 2',fontsize=6,labelpad=-7); ax.set_ylabel('Site 3',fontsize=6,labelpad=-7); ax.tick_params(labelsize=5.5,pad=-2)
    ax.view_init(elev=24,azim=-58); ax.set_box_aspect((1,1,.8))
    ax.set_title(('Additive' if col==0 else 'Non-additive')+rf' weights: $\Delta_{{23}}w={delta:+d}$'.replace('+0$','0$'),fontsize=8,pad=2)
    if col==0: ax.text2D(-.17,1.06,'d',transform=ax.transAxes,fontsize=11,fontweight='bold')
# d continuation — identifiability with one missing vertex.
ax=fig.add_subplot(gs[5,:]); ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(0,1)
ax.text(.5,.94,'Both weightings: total 100%; site 2 occupancy 40%; site 3 occupancy 30%',ha='center',fontsize=7.2,fontweight='medium')
for j in range(2):
    x0=.045+j*.49; pts=[(x0,.17),(x0+.095,.17),(x0,.63),(x0+.095,.63)]
    for a,b in [(0,1),(0,2),(1,3),(2,3)]:
        ax.plot(*zip(pts[a],pts[b]),color=GRY if j and 3 in (a,b) else PUR,lw=1.1,ls='--' if j and 3 in (a,b) else '-')
    for i,(xx,yy) in enumerate(pts):
        missing=j and i==3
        ax.scatter(xx,yy,s=68,facecolors='white' if missing else PUR,edgecolors=GRY if missing else PUR,zorder=3)
        ax.text(xx,yy,['∅','2','3','? ' if missing else '23'][i],ha='center',va='center',fontsize=5.3,color=GRY if missing else 'white',zorder=4)
    ax.text(x0+.13,.49,'Complete face' if not j else 'One weight unavailable',fontsize=7,weight='medium')
    ax.text(x0+.13,.22,r'$\Delta_{23}w$ identifiable' if not j else r'$\Delta_{23}w$ not identifiable*',fontsize=6.6)
ax.text(.5,-.02,'*From the available vertex weights alone, without additional constraints.',ha='center',fontsize=6,color=GRY)
# Keep the full prose legend in the manuscript rather than shrinking it into the figure.
save(fig,'configurational_weighted_shape')
