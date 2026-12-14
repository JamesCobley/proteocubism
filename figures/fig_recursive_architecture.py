from style import *
from cubism_core import DATA
import numpy as np, pandas as pd, json
from cubism_core import load_catalogue_states,to_masks
def Q(R):
    A=np.zeros((1,1),int)
    for _ in range(R):
        n=A.shape[0]; A=np.block([[A,np.eye(n,dtype=int)],[np.eye(n,dtype=int),A]])
    return A
fig=plt.figure(figsize=(7.2,7.0))
gs=fig.add_gridspec(2,5,width_ratios=[1,1,1,1,0.15],height_ratios=[1,2.6],hspace=0.42,wspace=0.35)
for k,R in enumerate([1,2,3,4]):
    ax=fig.add_subplot(gs[0,k]); A=Q(R); n=A.shape[0]
    ax.imshow(A,cmap=matplotlib.colors.ListedColormap(["white",PUR]),interpolation="nearest")
    for lev in range(R-1 if R>1 else 0):
        pass
    h=n/2-0.5
    ax.axhline(h,color=INK,lw=0.9); ax.axvline(h,color=INK,lw=0.9)
    if R>=2:
        for q in [n/4-0.5,3*n/4-0.5]:
            ax.plot([-0.5,n/2-0.5] if q<n/2 else [n/2-0.5,n-0.5],[q,q],color=INK,lw=0.5); ax.plot([q,q],[-0.5,n/2-0.5] if q<n/2 else [n/2-0.5,n-0.5],color=INK,lw=0.5)
    ax.set_xticks([]);ax.set_yticks([]); ax.set_title(fr"$A_{R}$  ($Q_{R}$, {n} states)",fontsize=8)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
    if k==0: panel(ax,"a")
axt=fig.add_subplot(gs[0,4]); axt.axis("off")
fig.text(0.5,0.655,r"$A_R=\left(\genfrac{}{}{0}{}{A_{R-1}\quad I}{I\quad A_{R-1}}\right)$: each coordinate doubles the architecture, joined by a perfect matching $I$",ha="center",fontsize=8)
# real support: H3.3, N-term excluded
cat=load_catalogue_states()
seq=pd.read_csv(DATA / "proteoforms.csv").query("`Entry Accession`=='P84243'")["Isoform Sequence"].iloc[0]
st=list(dict.fromkeys(tuple(c for c in s if c>1) for s in cat[cat.lattice_id=="P84243"].state))
m,co=to_masks(st); n=len(co); lab=[f"{seq[c]}{c}" for c in co]
freq=np.array([sum(x>>i&1 for x in m) for i in range(n)]); order=list(np.argsort(-freq,kind="stable"))
key=lambda x: sum(((x>>s)&1)<<(n-1-j) for j,s in enumerate(order))
N=sorted(set(m),key=key); NN=len(N); D=3
ax=fig.add_subplot(gs[1,0:3])
M=np.zeros((NN,NN))
for a in range(NN):
    for b in range(NN):
        d=N[a]^N[b]
        if a==b: M[a,b]=3
        elif bin(d).count("1")==1: M[a,b]=2 if int(np.log2(d)) in order[:D] else 1
ax.imshow(M,cmap=matplotlib.colors.ListedColormap(["white",GRY,TEAL,PUR]),interpolation="nearest",vmin=0,vmax=3)
def split(lo,hi,lev):
    if lev>=D or hi-lo<2: return
    s=order[lev]; mid=lo
    while mid<hi and not (N[mid]>>s)&1: mid+=1
    if lo<mid<hi:
        lw=[1.1,0.7,0.45][lev]
        ax.plot([lo-0.5,hi-0.5],[mid-0.5,mid-0.5],color=INK,lw=lw); ax.plot([mid-0.5,mid-0.5],[lo-0.5,hi-0.5],color=INK,lw=lw)
        if lev==0:
            ax.text((lo+mid)/2,-1.5,f"face {lab[s]} = 0",ha="center",fontsize=7.5); ax.text((mid+hi)/2,-1.5,f"face {lab[s]} = 1",ha="center",fontsize=7.5)
    split(lo,mid,lev+1); split(mid,hi,lev+1)
split(0,NN,0)
ax.set_xticks([]);ax.set_yticks([]); panel(ax,"b")
ax.set_title(f"Histone H3.3 observed support: {NN} states on {n} sites\nsplit order {', '.join(lab[s] for s in order[:D])} (most frequently modified first)",fontsize=8,pad=18)
for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
# legend panel
axl=fig.add_subplot(gs[1,3:5]); axl.axis("off"); panel(axl,"c")
from matplotlib.patches import Patch
axl.legend(handles=[Patch(fc=PUR,label="Observed configuration (diagonal)"),Patch(fc=TEAL,label="Single-site flip at a split site\n(cross-face matching retained)"),
                    Patch(fc=GRY,label="Single-site flip within a face"),Patch(fc="white",ec=GRYL,label="No Hamming-1 relation in support")],loc="upper left",frameon=False,fontsize=7,bbox_to_anchor=(-0.05,0.95))
axl.text(-0.05,0.55,"Native architecture (a) is\nperfectly regular. The observed\nsupport (b) retains parts of it:\ncross-face identity blocks are\npartially filled, and fill differs\nbetween splits.\n\nEvery block of (b) is a principal\nsubmatrix of the native operator.",fontsize=7,va="top",transform=axl.transAxes)
save(fig,"recursive_architecture")
