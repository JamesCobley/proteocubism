from style import *
from cubism_core import DATA
import numpy as np, pandas as pd, networkx as nx
from itertools import combinations
from matplotlib.patches import Polygon
from cubism_core import load_catalogue_states,to_masks,support_cubical,support_organisation
raw=pd.read_csv(DATA / "proteoforms.csv")
cat=load_catalogue_states()
B=pd.read_csv(RESULTS / "catalogue_topology_factorisation.csv").set_index("lattice_id"); F=pd.read_csv(RESULTS / "catalogue_topology_factorisation.csv").set_index("lattice_id")
CC=[PUR,TEAL,COR,"#BA7517","#185FA5","#D4537E","#5F5E5A","#639922"]
L="abcdefghijklmnop"
def get(acc):
    seq=raw.loc[raw["Entry Accession"]==acc,"Isoform Sequence"].iloc[0]
    desc=raw.loc[raw["Entry Accession"]==acc,"Entry Description"].iloc[0]
    hist="Histone" in desc
    st=list(dict.fromkeys(tuple(c for c in s if c>1) for s in cat[cat.lattice_id==acc].state))
    m,co=to_masks(st); return sorted(set(m)),len(co),[f"{seq[c]}{c if hist else c+1}" for c in co],hist
def layout(S,n):
    rows={}
    for x in S: rows.setdefault(bin(x).count("1"),[]).append(x)
    ks=sorted(rows); P={}
    for k in ks:
        r=rows[k]
        if k==ks[0]: r=sorted(r)
        else:
            def bc(x):
                nb=[P[y][0] for y in S if bin(x^y).count("1")==1 and bin(y).count("1")==k-1 and y in P]
                return np.mean(nb) if nb else 0.0
            r=sorted(r,key=lambda x:(bc(x),x))
        w=len(r)
        for j,x in enumerate(r): P[x]=np.array([(j-(w-1)/2)*1.0,k*1.3])
    return P,rows
def draw(ax,acc,title):
    S,n,labs,hist=get(acc); Sset=set(S); P,rows=layout(S,n)
    G=nx.Graph(); G.add_nodes_from(S)
    for x in S:
        for i in range(n):
            y=x|1<<i
            if y!=x and y in Sset: G.add_edge(x,y)
    comp={x:ci for ci,c in enumerate(sorted(nx.connected_components(G),key=len,reverse=True)) for x in c}
    sqe=set()
    for x in S:
        for i,j in combinations(range(n),2):
            if x>>i&1 or x>>j&1: continue
            cyc=[x,x|1<<i,x|1<<i|1<<j,x|1<<j]
            if all(c in Sset for c in cyc):
                ax.add_patch(Polygon([P[c] for c in cyc],closed=True,fc=TEALL,ec="none",alpha=0.5,zorder=0))
                for a,b in zip(cyc,cyc[1:]+cyc[:1]): sqe.add(frozenset((a,b)))
    bridges={frozenset(e) for e in nx.bridges(G)}
    for a,b in G.edges():
        e=frozenset((a,b)); loop=(e not in bridges) and (e not in sqe)
        ax.plot(*zip(P[a],P[b]),color=COR if loop else CC[comp[a]%len(CC)],lw=1.5 if loop else 0.9,ls=(0,(3,1.5)) if loop else "-",zorder=1)
    big=len(S)>18
    for x in S:
        t="".join(L[i] for i in range(n) if x>>i&1) or "∅"
        ax.scatter(*P[x],s=70 if big else 115,c=CC[comp[x]%len(CC)],edgecolors="white",linewidths=0.5,zorder=3)
        fs=(4.6 if len(t)<3 else 3.8 if len(t)<5 else 3.1) if big else (5.4 if len(t)<3 else 4.4 if len(t)<5 else 3.6)
        ax.text(*P[x],t,ha="center",va="center",fontsize=fs,color="white",zorder=4)
    xs=np.array([p[0] for p in P.values()]); ax.set_xlim(xs.min()-1.1,xs.max()+0.7); ax.set_ylim(min(rows)*1.3-0.6,max(rows)*1.3+0.6); ax.axis("off")
    for k in rows: ax.text(xs.min()-1.05,k*1.3,f"k={k}",fontsize=5.5,color=GRY,va="center")
    c=support_cubical(S,n); o=support_organisation(S,n); b=B.loc[acc]; f=F.loc[acc]
    poly=f"{len(S)}"+"".join(f" + {v}t" + ("" if p==1 else f"$^{p}$") for p,v in [(1,int(round(o['edges_per_state']*len(S)))),(2,c['squares']),(3,c['cubes'])] if v)
    ax.set_title(title,fontsize=7.8,pad=2,loc="left")
    fac=f.factor_sizes if f.n_blocks>1 else "prime"
    info=(f"N={len(S)}, sites={n};  $C_S(t)$ = {poly}\n"
          f"isometric {'✓' if o['isometric']==1 else '✗'}   daisy {'✓' if c['daisy_closed']==1 else '✗'}   $\\kappa$={c['kappa']:.2f}   factors: {fac}\n"
          f"$\\beta_0$={int(b.b0)}  $\\beta_1$={int(b.b1)}  $\\chi$={int(b.chi)}   median closure {c['median_closure']:.2f}   daisy fill {c['daisy_fill']:.2f}\n"
          +"   ".join(f"{L[i]}={l}" for i,l in enumerate(labs)))
    ax.text(0.0,-0.02,info,transform=ax.transAxes,ha="left",va="top",fontsize=5.6,linespacing=1.4)
def gallery(items,name,head):
    fig,axs=plt.subplots(3,2,figsize=(7.2,9.6),gridspec_kw=dict(hspace=0.55,wspace=0.22,top=0.95,bottom=0.115))
    for ax,(acc,t),l in zip(axs.ravel(),items,"abcdef"): draw(ax,acc,t); ax.text(-0.07,1.035,l,transform=ax.transAxes,fontsize=10,fontweight="bold")
    fig.suptitle(head,fontsize=9.5,y=0.985,x=0.02,ha="left",fontweight="bold")
    fig.text(0.02,0.005,"Human proteoform catalogue; isoform frame; N-terminal coordinates excluded; histones in histone numbering, others UniProt. Vertices by grade k; labels list modified sites.\n"
             "Colours: connected components. Shaded: complete squares. Dashed coral edges: on a cycle but in no complete square (where loops sit). $C_S(t)$: cube polynomial.",fontsize=5.8,color="#444441",va="bottom")
    save(fig,name)
g1=[("P63313","Thymosin β-10: daisy-closed, one cube"),("P52926","HMGA2: isometric, square-rich"),
    ("P30041","Peroxiredoxin-6: isometric product"),("P20962","Parathymosin: isometric, not daisy"),
    ("P00441","SOD1: connected, not isometric"),("P63241","eIF5A-1: connected, 8 cubes")]
g2=[("P10599","Thioredoxin: two components"),("Q06830","Peroxiredoxin-1: two components"),
    ("P16401","Histone H1.5: eight components"),("P60903","S100-A10: connected, two loops"),
    ("P05141","ADP/ATP translocase 2: two loops"),("P16949","Stathmin: two components, one loop")]
gallery(g1,"gallery_geometry_preserved","Observed supports that preserve or nearly preserve native geometry")
gallery(g2,"gallery_geometry_broken","Observed supports that fragment or enclose loops")
