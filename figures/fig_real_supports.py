from style import *
from cubism_core import DATA
import numpy as np, pandas as pd
from itertools import combinations
from matplotlib.patches import Polygon
from cubism_core import load_catalogue_states,to_masks,support_cubical,support_organisation
raw=pd.read_csv(DATA / "proteoforms.csv")
cat=load_catalogue_states()
B=pd.read_csv(RESULTS / "catalogue_topology_factorisation.csv").set_index("lattice_id")
def get(acc,hist):
    seq=raw.loc[raw["Entry Accession"]==acc,"Isoform Sequence"].iloc[0]
    st=list(dict.fromkeys(tuple(c for c in s if c>1) for s in cat[cat.lattice_id==acc].state))
    m,co=to_masks(st); labs=[f"{seq[c]}{c if hist else c+1}" for c in co]
    return sorted(set(m)),len(co),labs
def draw(ax,S,n,labs,title,acc):
    S=set(S); rows={}
    for x in sorted(S,key=lambda x:(bin(x).count("1"),x)): rows.setdefault(bin(x).count("1"),[]).append(x)
    P={}
    for k,r in rows.items():
        r=sorted(r,key=lambda x:sum(i*((x>>i)&1) for i in range(n))/max(1,bin(x).count("1")))
        for j,x in enumerate(r): P[x]=np.array([(j-(len(r)-1)/2)*1.0,k*1.25])
    for x in S:
        for i,j in combinations(range(n),2):
            if x>>i&1 or x>>j&1: continue
            cyc=[x,x|1<<i,x|1<<i|1<<j,x|1<<j]
            if all(c in S for c in cyc): ax.add_patch(Polygon([P[c] for c in cyc],closed=True,fc=TEALL,ec="none",alpha=0.6,zorder=0))
    for x in S:
        for i in range(n):
            y=x|1<<i
            if y!=x and y in S: ax.plot(*zip(P[x],P[y]),color=PUR,lw=1.1,zorder=1)
    for x in S:
        ax.scatter(*P[x],s=150,c=PUR,edgecolors="white",linewidths=0.6,zorder=3)
        t="".join("abcdefghij"[i] for i in range(n) if x>>i&1) or "∅"
        ax.text(*P[x],t,ha="center",va="center",fontsize=5.6 if len(t)<4 else (4.6 if len(t)==4 else 3.9),color="white",zorder=4)
    xs=np.array([p[0] for p in P.values()]); ax.set_xlim(xs.min()-0.9,xs.max()+0.9)
    ax.set_ylim(-0.7,max(rows)*1.25+0.7); ax.axis("off")
    for k in rows: ax.text(xs.min()-0.85,k*1.25,f"k={k}",fontsize=6,color=GRY,va="center")
    c=support_cubical(sorted(S),n); o=support_organisation(sorted(S),n); b=B.loc[acc]
    ax.set_title(title,fontsize=8.3,pad=3)
    info=(f"{len(S)} states, {n} sites\ncube polynomial: $c_2$={c['squares']}, $c_3$={c['cubes']}\n"
          f"isometric: {'yes' if o['isometric']==1 else 'no'}; daisy: {'yes' if c['daisy_closed']==1 else 'no'}\n"
          f"$\\kappa$={c['kappa']:.2f};  $\\beta_0$={int(b.b0)}, $\\beta_1$={int(b.b1)}, $\\chi$={int(b.chi)}\n"
          +"\n".join("  ".join(f"{'abcdefghij'[i]}={l}" for i,l in list(enumerate(labs))[j:j+3]) for j in range(0,len(labs),3)))
    ax.text(0.5,-0.01,info,transform=ax.transAxes,ha="center",va="top",fontsize=6.4,linespacing=1.35)
fig,axs=plt.subplots(1,3,figsize=(7.2,3.9),gridspec_kw=dict(wspace=0.22))
ex=[("Q99878",True,"Daisy-closed, contractible\nHistone H2A type 1-J"),
    ("P49006",False,"Isometric, not daisy-closed\nMARCKS-related protein"),
    ("P04792",False,"Not isometric, one loop\nHsp27 (HSPB1)")]
for ax,(acc,h,t),l in zip(axs,ex,"abc"):
    S,n,labs=get(acc,h); draw(ax,S,n,labs,t,acc); panel(ax,l)
fig.text(0.5,-0.2,"Observed supports from the human proteoform catalogue (isoform frame, N-terminal coordinates excluded), drawn by grade k.\nEdges: Hamming-1 relations within the support. Shaded: complete squares (2-cells of $K(S)$). Node labels: modified sites (letters as listed); ∅ = unmodified.",ha="center",fontsize=6.6,color="#444441")
save(fig,"real_supports_as_complexes")
