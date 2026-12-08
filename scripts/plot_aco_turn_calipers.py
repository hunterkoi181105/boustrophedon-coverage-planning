"""Paired map-level effects for the ACO turning experiment."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results/aco_turn_calipers_tuning"
METRICS = ["vertex_turn_count", "total_length", "absolute_turn_angle_rad", "lane_reversals"]
NAMES = ["Vertex turns", "Route length", "Total turning angle", "Lane reversals"]


def contrasts(data, seeds=(0, 1, 2)):
    keys = ["map", "seed"]
    effects = []
    for cal in (0, 1):
        sub = data[data.calipers == cal]
        for w in (1, 5):
            effects.append(("weight", w, cal, sub[sub.weight == w], sub[sub.weight == 0]))
    for w in (0, 1, 5):
        sub = data[data.weight == w]
        effects.append(("calipers", w, 1, sub[sub.calipers == 1], sub[sub.calipers == 0]))
    result = []
    for kind, w, cal, treatment, control in effects:
        t = treatment.set_index(keys)[METRICS].sort_index()
        c = control.set_index(keys)[METRICS].sort_index()
        expected = pd.MultiIndex.from_product([sorted(data["map"].unique()), seeds], names=keys)
        assert len(expected) == 30 * len(seeds) and t.index.equals(expected) and c.index.equals(expected)
        diff = t - c
        pct = 100 * diff / c
        frame = diff.join(pct.add_suffix("_pct")).groupby(level="map").median().reset_index()
        result.append(frame.assign(comparison=kind, weight=w, calipers=cal))
    return pd.concat(result,ignore_index=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"text.usetex":False, "pdf.fonttype":42, "axes.spines.top":False,
                         "axes.spines.right":False, "font.size":10})
    data = pd.read_csv(OUT/"runs.csv")
    changes = contrasts(data)
    changes.to_csv(OUT/"paired_map_effects.csv",index=False)
    summary = []
    for key, group in changes.groupby(["comparison","weight","calipers"]):
        for col in METRICS:
            d=group[col]
            summary.append([*key,col,len(d),*d.quantile([.25,.5,.75]),
                            group[col+"_pct"].median(),(d < -1e-7).sum(),(d.abs() <= 1e-7).sum(),(d > 1e-7).sum()])
    pd.DataFrame(summary,columns=["comparison","weight","calipers","metric","maps","q25_change","median_change",
        "q75_change","median_percent","lower","tied","higher"]).to_csv(OUT/"summary.csv",index=False)

    def save(fig, name):
        for ext in ["png","pdf"]:
            fig.savefig(OUT/f"{name}.{ext}",bbox_inches="tight",dpi=220)
        plt.close(fig)

    fig, axes=plt.subplots(1,3,figsize=(11.2,4.5))
    fig.subplots_adjust(left=.075,right=.98,top=.74,bottom=.26,wspace=.30)
    colors=["#21618a","#c06231"]
    for ax,col,title in zip(axes,METRICS,NAMES):
        ax.axhline(0,color=".55",ls="--",lw=1)
        for cal,color in enumerate(colors):
            sub=changes[(changes.comparison=="weight")&(changes.calipers==cal)]
            vals=[sub.loc[sub.weight==w,col+"_pct"] for w in [1,5]]
            q=np.quantile(vals,[.25,.5,.75],axis=1)
            xs=np.arange(2)+(.09 if cal else -.09)
            ax.errorbar(xs,q[1],yerr=[q[1]-q[0],q[2]-q[1]],fmt="o" if not cal else "s",
                        lw=2,capsize=5,color=color,label=["Four fixed angles","+ calipers direction"][cal])
        ax.set(xlim=(-.45,1.45),xticks=[0,1],xticklabels=["1","5"],title=title)
        ax.grid(axis="y",alpha=.18)
    axes[0].set_ylabel("Change from weight 0 (%)")
    fig.text(.04,.96,"What changes when ACO penalizes turning?",weight="bold",size=17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.51,.92),ncol=2,frameon=False)
    fig.text(.5,.14,"Turning weight (m/rad)",ha="center")
    fig.text(.04,.03,"Each contrast pairs the same map, angle policy and seed. Points show the median across 30 maps. Bars span the middle 50%.")
    save(fig,"turn_weight_effects")

    fig, axes=plt.subplots(1,3,figsize=(11.8,4.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.98,top=.73,bottom=.23,wspace=.14)
    sub=changes[changes.comparison=="calipers"]
    for ax,w in zip(axes,[0,1,5]):
        group=sub[sub.weight==w]
        ax.axhline(0,color=".58",lw=1)
        ax.axvline(0,color=".58",lw=1)
        ax.scatter(group.vertex_turn_count,group.total_length,s=30,color="#267c76",alpha=.62)
        ax.scatter(group.vertex_turn_count.median(),group.total_length.median(),marker="D",
                   s=62,color="#172f45",edgecolor="white",zorder=3)
        same = (group.vertex_turn_count == 0) & (group.total_length.abs() < 1e-7)
        ax.set_title(f"Weight {w} m/rad\n{same.sum()} of 30 maps at the origin", fontsize=10)
    axes[0].set_ylabel("Route-length change (m)")
    fig.text(.04,.94,"What changes when each cell gains a calipers direction?",weight="bold",size=17)
    fig.text(.04,.85,"Calipers minus four fixed angles. Lower left means fewer turns and a shorter route.")
    fig.text(.5,.12,"Change in number of vertex turns",ha="center")
    fig.text(.04,.025,"Each dot is one map, summarized by its median paired change across three seeds. Diamond shows the median on each axis.")
    save(fig,"calipers_effects")


if __name__=="__main__":
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"]=cfg
        plot()
