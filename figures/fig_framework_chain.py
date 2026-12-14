from style import *
from cubism_core import DATA
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(7.2,4.4)); ax.axis("off"); ax.set_xlim(0,3); ax.set_ylim(0,2.25)
items=[("Native configurational\nspace",r"$Q_R=\{0,1\}^R$","All possible identities\nand relations","#F1EFE8",INK),
       ("Empirical support",r"$S\subseteq Q_R$","Observed molecular identities",PURL,"#3C3489"),
       ("Observed daisy cube",r"$D(S)=\bigcup_{x\in S}\,[\mathbf{0},x]$","Identifiable anchored\ncoefficients","#E1F5EE","#085041"),
       ("Cubical complex",r"$K(S)$","Identifiable local relations;\ntopology and shape","#E1F5EE","#085041"),
       ("Exact weighted shape",r"$W_S:|K(S)|\to\mathbb{R}$","Local multilinear extensions,\nmixed differences, spectra","#FAECE7","#712B13"),
       ("Statistical resolution",r"$\mathrm{Var}(D_m)=\mathbf{c}^{\top}\Sigma\,\mathbf{c}$","Measurement uncertainty\npropagated exactly","#FAECE7","#712B13")]
w,h=0.86,0.82
pos=[(0.07,1.27),(1.07,1.27),(2.07,1.27),(2.07,0.22),(1.07,0.22),(0.07,0.22)]
for (t,f,d,bg,tc),(x,y) in zip(items,pos):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.015,rounding_size=0.04",fc=bg,ec=tc,lw=0.9))
    ax.text(x+w/2,y+h-0.13,t,ha="center",va="center",fontsize=8.5,fontweight="bold",color=tc)
    ax.text(x+w/2,y+h/2-0.01,f,ha="center",va="center",fontsize=10,color=tc)
    ax.text(x+w/2,y+0.17,d,ha="center",va="center",fontsize=7.4,color=tc)
arr=dict(arrowstyle="-|>",color=INK,lw=0.9)
ax.annotate("",xy=(1.06,1.68),xytext=(0.95,1.68),arrowprops=arr)
ax.annotate("",xy=(2.06,1.68),xytext=(1.95,1.68),arrowprops=arr)
ax.annotate("",xy=(2.5,1.05),xytext=(2.5,1.255),arrowprops=arr)
ax.annotate("",xy=(1.95,0.63),xytext=(2.06,0.63),arrowprops=arr); ax.text(2.005,0.55,"+ weights",fontsize=6.5,color="#712B13",ha="center",style="italic")
ax.annotate("",xy=(0.95,0.63),xytext=(1.06,0.63),arrowprops=arr)
ax.text(0.07,2.17,"Exact from identity alone (support only)",fontsize=7.5,color="#085041",fontweight="bold")
ax.text(0.07,0.08,"Exact given measured weights",fontsize=7.5,color="#712B13",fontweight="bold")
save(fig,"framework_chain")
