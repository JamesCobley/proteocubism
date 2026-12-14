from style import *
from cubism_core import DATA
import numpy as np, pandas as pd
C=pd.read_csv(RESULTS / "catalogue_cubical.csv"); B=pd.read_csv(RESULTS / "catalogue_topology_factorisation.csv")
M=C.merge(B[["lattice_id","b0","b1","b2","chi"]],on="lattice_id")
bins=[2,4,8,20,200]; labs=["3–4","5–8","9–20",">20"]
M["bin"]=pd.cut(M.n_obs,bins,labels=labs)
def cls(r):
    if r.daisy_closed==1: return "Daisy-closed"
    if r.isometric==1: return "Isometric, not daisy"
    if r.b1>0: return "Not isometric, with loops"
    if r.b0>1: return "Not isometric, fragmented"
    return "Not isometric, connected"
M["cls"]=M.apply(cls,axis=1)
assert ((M.b0==1)&(M.b1==0)&(M.b2==0))[M.daisy_closed==1].all(), "theorem: downward closed => contractible"
assert (M.isometric[M.daisy_closed==1]==1).all(), "theorem: downward closed => isometric"
order=["Daisy-closed","Isometric, not daisy","Not isometric, connected","Not isometric, fragmented","Not isometric, with loops"]
cols=[TEAL,TEALL,GRYL,GRY,COR]
fig,axs=plt.subplots(1,3,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1.25,1,1],wspace=0.45))
ax=axs[0]; T=pd.crosstab(M.bin,M.cls,normalize="index").reindex(columns=order).fillna(0)
bottom=np.zeros(len(T))
for c,col in zip(order,cols):
    ax.bar(range(len(T)),T[c],bottom=bottom,color=col,width=0.7,edgecolor="white",lw=0.6,label=c); bottom+=T[c].values
ns=M.groupby("bin",observed=True).size()
ax.set_xticks(range(len(T)),[f"{l}\n(n={ns[l]})" for l in T.index]); ax.set_ylabel("Fraction of proteins"); ax.set_xlabel("Observed states per protein")
ax.set_ylim(0,1); ax.legend(frameon=False,fontsize=6,loc="upper center",bbox_to_anchor=(0.5,-0.3),ncol=2); panel(ax,"a")
ax.set_title("Support classes (exact)",fontsize=8.5)
ax=axs[1]
g=M.groupby("bin",observed=True)
x=np.arange(len(labs))
ax.plot(x,g.isometric.mean(),"-o",color=PUR,lw=1.6,ms=4,label="isometric")
ax.plot(x,(M.assign(c=(M.b0==1)&(M.b1==0)&(M.b2==0)).groupby("bin",observed=True).c.mean()),"-s",color=TEAL,lw=1.6,ms=4,label="contractible")
ax.plot(x,g.daisy_closed.mean(),"--^",color=TEAL,lw=1.2,ms=4,label="daisy-closed")
ax.plot(x,(M.b1>0).groupby(M.bin,observed=True).mean(),"-D",color=COR,lw=1.6,ms=3.5,label=r"loops ($\beta_1>0$)")
ax.set_xticks(x,labs); ax.set_ylim(0,1.02); ax.set_xlabel("Observed states per protein"); ax.set_ylabel("Fraction of proteins")
ax.legend(frameon=False,fontsize=6,loc="upper right"); panel(ax,"b"); ax.set_title("Geometry and topology",fontsize=8.5,pad=6)
ax=axs[2]
M["contr"]=(M.b0==1)&(M.b1==0)&(M.b2==0)
grp=[("Daisy-\nclosed",M[M.daisy_closed==1],TEAL,"theorem"),("Isometric,\nnot daisy",M[(M.isometric==1)&(M.daisy_closed==0)],TEALL,"observed"),
     ("Not\nisometric",M[M.isometric==0],GRY,"")]
vals=[g.contr.mean() for _,g,_,_ in grp]
ax.bar(range(3),[1,1,1],color="#F1EFE8",width=0.65)
ax.bar(range(3),vals,color=[c for _,_,c,_ in grp],width=0.65)
for i,((lab,g,c,note),v) in enumerate(zip(grp,vals)):
    ax.text(i,min(v,1)+0.03,f"{v:.0%}\n(n={len(g)})",ha="center",va="bottom",fontsize=6.5,color=INK)
    if note: ax.text(i,0.5,note,ha="center",va="center",fontsize=6.3,color="white",style="italic",rotation=90)
ax.set_xticks(range(3),[l for l,_,_,_ in grp],fontsize=6.8); ax.set_ylim(0,1.22); ax.set_yticks([0,0.5,1])
ax.set_ylabel("Fraction contractible"); panel(ax,"c"); ax.set_title("Contractibility by class",fontsize=8.5)
save(fig,"classification_topology")

