"""Plot the five turn-weight contrasts against the matched zero-weight control."""
import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from run_turn_weight_grid import OUT, GRID
from plot_four_solver_turn_calipers import SOLVERS, LABELS, COLS, TITLES


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    data = pd.read_csv(OUT/"runs.csv")
    keys = ["algorithm", "calipers", "map", "seed"]
    control = data.loc[data.weight == 0, keys + COLS]
    trials = data[data.weight > 0].merge(control, on=keys, suffixes=("", "_zero"), validate="many_to_one")
    assert len(trials) == 1800 and len(control) == 360
    for col in COLS:
        assert (trials[col + "_zero"] > 0).all()
        trials[col] = 100 * (trials[col] - trials[col + "_zero"]) / trials[col + "_zero"]
    paired = trials.groupby(["algorithm","calipers","weight","map"])[COLS].median()
    paired.to_csv(OUT/"paired_effects_pct.csv")
    stats = paired.groupby(level=["algorithm","calipers","weight"]).quantile([.25,.5,.75])
    stats.index.names = ["algorithm","calipers","weight","quantile"]
    stats.to_csv(OUT/"quartiles_pct.csv")
    assert (paired.groupby(level=["algorithm","calipers","weight"]).size() == 30).all()

    plt.rcdefaults()
    plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(4,2,figsize=(10,8.4),sharex=True,sharey="col")
    fig.subplots_adjust(left=.16,right=.975,bottom=.13,top=.83,hspace=.23,wspace=.17)
    colors = ["#23648a","#ad512b"]
    weights = GRID[1:]
    positions = np.arange(len(weights))
    for i,(algorithm,label) in enumerate(zip(SOLVERS,LABELS)):
        for j,metric in enumerate(COLS):
            ax=axes[i,j]
            ax.axhline(0,color=".52",lw=1,ls="--")
            ax.grid(axis="y",alpha=.15)
            for policy in (0,1):
                q=stats[metric].xs((algorithm,policy)).unstack("quantile").loc[list(weights)]
                offset=(-.08,.08)[policy]
                ax.errorbar(positions+offset,q[.5],yerr=[q[.5]-q[.25],q[.75]-q[.5]],
                            fmt=("o","s")[policy],color=colors[policy],capsize=3,ms=4.5)
            ax.set_xticks(positions,[f"{w:g}" for w in weights])
            if i==0:
                ax.set_title(TITLES[j]+" change (%)",fontweight="bold")
            if j==0:
                ax.set_ylabel(label, fontweight="bold")
    fig.text(.055,.96,"How does turning weight change turns and route length?",size=17,weight="bold")
    fig.text(.055,.92,"Relative to weight 0 on the same map, solver, angle policy and seed. Negative values mean fewer turns or shorter routes.")
    fig.legend(handles=[Line2D([],[],marker=m,ls="",color=c,label=l) for m,c,l in
                        zip(["o","s"],colors,["Four fixed angles","Four fixed angles + calipers"])],
               loc="upper center",bbox_to_anchor=(.53,.905),ncol=2,frameon=False)
    fig.text(.54,.065,"Turning weight (m/rad)",ha="center",fontsize=12)
    fig.text(.055,.017,"Markers show medians across 30 tuning maps. Bars span the middle 50%. Each ACO map uses the median of three paired seeds.",size=9)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"turn_weight_effects.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"] = cfg
        main()
