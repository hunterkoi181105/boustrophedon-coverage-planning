"""Plot the original distance-only GTSP gap in two successive improvements."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1] / "results/ac300_heldout_balanced_tree_tuned_aco"
d = pd.read_csv(root / "gtsp_exact_gap.csv").sort_values(["num_cells","gap_pct"], ascending=[True,False])
assert d["map"].nunique() == len(d) == 30
exact = d.exact_total_length
first = 100*(d.heuristic_total_length-d.fixed_order_optimum_m)/exact
second = 100*(d.fixed_order_optimum_m-exact)/exact
np.testing.assert_allclose(first+second,d.gap_pct,atol=1e-8)
assert min(first.min(),second.min()) >= -1e-8
with TemporaryDirectory() as cfg:
    os.environ["MPLCONFIGDIR"] = cfg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcdefaults()
    ink="#193448"
    plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"font.size":10,
                         "text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink})
    fig,ax=plt.subplots(figsize=(8.2,9.5))
    fig.subplots_adjust(left=.17,right=.965,top=.842,bottom=.09)
    fig.text(.045,.957,"How much shorter could the GTSP route be?",weight="bold",size=17)
    fig.text(.045,.921,"Each bar shows the extra distance above the exact GTSP route on one held-out map.",size=10.5)
    colors=["#0d797a","#cb671f"]
    for i,desc in enumerate(["1. Keep the cell order and choose the best sweep in each cell.",
                             "2. Save additional distance by optimizing the cell order and sweeps together."]):
        y=.887-.03*i
        fig.add_artist(plt.Rectangle((.046,y-.002),.027,.012,transform=fig.transFigure,color=colors[i]))
        fig.text(.086,y,desc,size=10.3)
    pos=np.arange(len(d))+(d.num_cells.to_numpy()==7)*1.9
    ax.barh(pos,first,color=colors[0],height=.68)
    ax.barh(pos,second,left=first,color=colors[1],height=.68)
    for y,v in zip(pos,d.gap_pct):
        ax.annotate(f"{v:.2f}%",(v,y),xytext=(4,0),textcoords="offset points",va="center",size=8.7)
    for n in [4,7]:
        group=pos[d.num_cells==n]
        ax.text(-.14,group.min()-1.05,f"{n} cells   ·   {len(group)} maps",transform=ax.get_yaxis_transform(),weight="bold",va="center")
    ax.set_yticks(pos,d["map"],size=8.6)
    ax.set_ylim(pos.max()+.7,-1.9)
    ax.set_xlim(0,3.32)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.grid(axis="x",color="#dce4e8",lw=.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_xlabel("Extra distance as a percentage of the exact route length",labelpad=9)
    for ext in ("pdf","png"):
        fig.savefig(root/("gtsp_exact_gap."+ext),dpi=260,bbox_inches="tight",pad_inches=.16)
    plt.close(fig)
