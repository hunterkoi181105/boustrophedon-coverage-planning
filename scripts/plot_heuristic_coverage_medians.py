"""Plot observed per-cell-count medians for the original two-angle planners."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]/'results/ac300_heldout_balanced_tree_tuned_aco'
out=root/'figures'/'heuristic_coverage_medians'
d=pd.read_csv(root/'runs.csv')
cols=['coverage_percent','lane_reversal_count','overlap_excess_percent']
def read(a):
    t=d[(d.algorithm==a)&(d.seed==0)].set_index('map',verify_integrity=True).sort_index()
    assert len(t)==270 and t.status.eq('ok').all() and t.turn_weight.eq(0).all() and t.candidate_angles_deg.eq('[90.0, 0.0]').all()
    return t[['num_cells']+cols]
g,o,h=map(read,['tsp-greedy','tsp-2opt','gtsp'])
np.testing.assert_allclose(g,o,atol=1e-8,rtol=0)
assert g.index.equals(o.index) and g.num_cells.equals(h.num_cells)
groups=[t.groupby("num_cells")[cols].median() for t in (g,o,h)]
counts=g.groupby("num_cells").size()
print(counts.to_dict())
table=pd.concat([v.assign(maps=counts,planner=name) for v,name in zip(groups,["TSP greedy","TSP 2-opt","GTSP heuristic"])])
table.to_csv(out.with_suffix(".csv"))
with TemporaryDirectory() as cfg:
    os.environ["MPLCONFIGDIR"]=cfg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter,MaxNLocator
    plt.rcdefaults()
    ink="#193448"
    plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"font.size":10,"text.color":ink,"axes.labelcolor":ink,"axes.titlecolor":ink,"xtick.color":ink,"ytick.color":ink,"xtick.major.size":0,"ytick.major.size":0})
    fig,axes=plt.subplots(1,3,figsize=(12,4.15))
    fig.subplots_adjust(left=.065,right=.986,bottom=.21,top=.765,wspace=.27)
    for ax,c,title in zip(axes,cols,["Coverage (%)","Lane reversals","Excess overlap (%)"]):
        for data,label,color,marker,style in [(groups[0],"TSP greedy and TSP 2-opt","#286593","o","-"),(groups[2],"GTSP heuristic","#964881","s","--")]:
            ax.plot(data.index,data[c],label=label,color=color,marker=marker,ms=4.2,mec="white",mew=.5,lw=1.45,ls=style)
        ax.set_title(title,loc="left",weight="bold",size=12,pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce5eb",lw=.8)
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(10,61,10))
        ax.set_xlim(2,66)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.tick_params(pad=5)
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False,fontsize=11,handlelength=3)
    fig.text(.52,.063,"Decomposed cells per map",ha="center",size=11)
    for ext in [".pdf",".png"]:
        fig.savefig(out.with_suffix(ext),bbox_inches="tight",pad_inches=.14,dpi=300)
    plt.close(fig)
