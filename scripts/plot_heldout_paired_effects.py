"""Compare the two completed AC300 held-out runs, pairing seeds before maps."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
cfg=TemporaryDirectory()
os.environ["MPLCONFIGDIR"]=cfg.name
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcdefaults()
plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                     "text.color":"#173249","axes.labelcolor":"#173249","axes.titlecolor":"#173249",
                     "xtick.color":"#41586b","ytick.color":"#41586b","xtick.major.size":0,"ytick.major.size":0})
old=Path(__file__).resolve().parents[1]/"results/ac300_heldout_balanced_tree_tuned_aco"
new=old.with_name(old.name+"_calipers_weight_0p5")
out=new/"figures"
names={"tsp-greedy":"TSP greedy","tsp-2opt":"TSP 2-opt","gtsp":"GTSP heuristic","aco":"ACO"}
colors=["#477399","#bb681d","#825696","#007868"]
metrics={"vertex_turn_count":"Vertex turns","total_length":"Route length",
         "absolute_turn_angle_rad":"Total absolute heading change","overlap_excess_percent":"Excess overlap"}
def read(folder,w):
    d=pd.read_csv(folder/"runs.csv")
    d=d[d.algorithm.isin(names)&((d.seed==0)|(d.algorithm=="aco"))]
    assert d.status.eq("ok").all() and d.turn_weight.eq(w).all()
    d=d.set_index(["map","algorithm","seed"],verify_integrity=True).sort_index()
    assert len(d)==1620 and len(d.index.levels[0])==270
    for a in names:
        t=d.xs(a,level=1)
        assert set(t.index)=={(m,s) for m in d.index.levels[0] for s in (range(3) if a=="aco" else [0])}
    return d
b,f=read(old,0),read(new,.5)
for c in ["num_cells","swath","spacing","decomposition_angle_deg","bcd_method","aco_alpha","aco_beta","aco_evaporation","aco_ants","aco_iterations","closed","boundary_pass"]:
    pd.testing.assert_series_equal(b[c],f[c])
delta=(100*(f[list(metrics)]/b[list(metrics)]-1)).groupby(level=[0,1]).median()
assert np.isfinite(delta.values).all()
delta=delta.mask(delta.abs()<1e-8,0)
delta.to_csv(out/"heldout_paired_changes.csv")
def save(fig,name):
    for ext in ("pdf","png"):
        fig.savefig(out/(name+"."+ext),dpi=300,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(10.4,5.5))
fig.subplots_adjust(left=.135,right=.94,bottom=.14,top=.9,hspace=.59,wspace=.63)
for ax,(k,title) in zip(axs.flat,metrics.items()):
    ax.axvline(0,color="#8495a3",ls="--",lw=1)
    ax.set_title(title,loc="left",weight="bold",pad=9)
    ax.grid(axis="x",alpha=.2)
    ax.set_axisbelow(True)
    for i,a in enumerate(names):
        l,m,h=delta.xs(a,level=1)[k].quantile([.25,.5,.75])
        ax.errorbar(m,i,xerr=[[m-l],[h-m]],color=colors[i],fmt="o",capsize=4,lw=2,ms=7)
        ax.text(1.04,i,f"{m:.2f}%",transform=ax.get_yaxis_transform(),va="center",weight="bold",color=colors[i])
    ax.set_yticks(range(4),names.values())
    ax.set_ylim(3.55,-.55)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=.09)
fig.supxlabel("Paired change from the two-angle baseline (%)",size=11,y=.018)
save(fig,"heldout_paired_effects")
fig,axs=plt.subplots(1,2,figsize=(9.7,4.4),sharex=True,sharey=True)
fig.subplots_adjust(left=.095,right=.98,bottom=.18,top=.83,wspace=.12)
for ax,a,color in zip(axs,["gtsp","aco"],colors[2:]):
    t=delta.xs(a,level=1)
    x,y=t.total_length,t.vertex_turn_count
    n=((x<=0)&(y<0)).sum()
    print(a,n,((x>0)&(y<0)).sum(),(y<0).sum(),(x==0).sum())
    ax.axhline(0,color="#6b7d89",lw=.9)
    ax.axvline(0,color="#6b7d89",lw=.9)
    ax.scatter(x,y,color=color,alpha=.52,s=19,lw=0)
    ax.grid(alpha=.17)
    ax.set_axisbelow(True)
    ax.set_title(names[a],loc="left",weight="bold",pad=25)
    ax.text(0,1.035,f"Fewer turns, no extra distance on {n} of 270 maps",transform=ax.transAxes,size=9.5)
axs[0].set_ylabel("Change in vertex turns (%)")
fig.supxlabel("Change in route length (%)",size=11,y=.035)
save(fig,"heldout_turn_length_tradeoff")
