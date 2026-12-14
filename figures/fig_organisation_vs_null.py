from style import *
from cubism_core import DATA
import numpy as np, pandas as pd
C=pd.read_csv(RESULTS / "catalogue_cubical.csv"); P=pd.read_csv(RESULTS / "pairwise_null.csv")
labs=["3–4","5–8","9–20",">20"]; C["bin"]=pd.cut(C.n_obs,[2,4,8,20,200],labels=labs)
fig,axs=plt.subplots(2,2,figsize=(6.4,5.4),gridspec_kw=dict(wspace=0.38,hspace=0.6)); axs=axs.ravel()
for ax,(k,t),l in zip(axs[:3],[("kappa",r"Compactness $\kappa=|E|/h(N)$"),("median_closure","Median closure"),("daisy_fill","Daisy fill $|S|/|D(S)|$")],"abc"):
    T=C[C[k+"_sd"].fillna(0)>1e-9]; g=T.groupby("bin",observed=True)
    x=np.arange(len(labs))
    ax.plot(x,g[k].median(),"-o",color=PUR,lw=1.6,ms=4,label="observed")
    ax.plot(x,g[k+"_null"].median(),"--s",color=GRY,lw=1.4,ms=3.5,label="margin-preserving null")
    sig=g.apply(lambda d:(np.minimum(1,2*np.minimum(d[k+"_p_hi"],d[k+"_p_lo"]))<=0.05).mean())
    for xi,(s,v) in enumerate(zip(sig,g[k].median())): ax.text(xi,v+0.04,f"{s:.0%}",ha="center",fontsize=5.8,color=PUR)
    ax.set_xticks(x,labs,fontsize=6.5); ax.set_ylim(0,1.08); ax.set_title(t,fontsize=8.5,pad=8); ax.text(-0.2,1.08,l,transform=ax.transAxes,fontsize=11,fontweight="bold")
    ax.set_xlabel("States per protein",fontsize=7)
axs[0].set_ylabel("Median value"); axs[2].set_ylabel("Median value"); axs[1].legend(frameon=False,fontsize=6.3,loc="lower right")
ax=axs[3]
for _,r in P.iterrows():
    ax.plot([0,1,2],[r.edges_margin,r.edges_pair,r.edges_obs],color=GRYL,lw=0.5,zorder=0)
ax.scatter(np.zeros(len(P)),P.edges_margin,s=8,c=GRY,zorder=2); ax.scatter(np.ones(len(P)),P.edges_pair,s=8,c=TEAL,zorder=2); ax.scatter(np.full(len(P),2),P.edges_obs,s=8,c=PUR,zorder=2)
for i,c in enumerate(["edges_margin","edges_pair","edges_obs"]): ax.plot([i-0.25,i+0.25],[P[c].median()]*2,color=INK,lw=1.4)
ax.set_xticks([0,1,2],["margin\nnull","+ pairwise\nnull","observed"],fontsize=6.8); ax.set_ylabel("Edges per state")
ax.set_title(f"Beyond co-occurrence (>20 states, n={len(P)})",fontsize=8.5,pad=8); ax.text(-0.2,1.08,"d",transform=ax.transAxes,fontsize=11,fontweight="bold"); ax.set_xlim(-0.5,2.5)
fig.text(0.5,-0.04,"Statistical layer. Nulls preserve each state's grade and each site's modification frequency (and so the total pairwise Hamming distance exactly);\n"
         "(d) additionally preserves all pairwise site co-occurrences. (a–c) medians over proteins whose value varies under the null;\npercentages: proteins with two-sided p ≤ 0.05. N-terminal coordinates excluded.",ha="center",fontsize=6.4,color="#444441")
save(fig,"organisation_vs_null")
