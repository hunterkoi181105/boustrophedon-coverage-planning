"""Plot paired effects for four coverage planners on the same 30 tuning maps."""
import os
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from plot_aco_turn_calipers import contrasts, METRICS
from run_four_solver_turn_calipers import OUT, SOLVERS

LABELS = ["TSP greedy", "TSP 2-opt", "GTSP heuristic", "ACO"]
COLS = ["vertex_turn_count", "total_length"]
TITLES = ["Vertex turns", "Route length"]
TOL = 1e-7


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcdefaults()
    plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    runs = pd.read_csv(OUT/"runs.csv")
    changes = pd.concat([contrasts(g, seeds=range(3) if a == "aco" else [0]).assign(algorithm=a) for a,g in runs.groupby("algorithm")])
    assert len(changes)==30*7*4
    changes.to_csv(OUT/"paired_map_effects.csv",index=False)
    summary=[]
    for key,g in changes.groupby(["algorithm","comparison","weight","calipers"]):
        for metric in METRICS:
            x=g[metric]
            pct=g[metric+"_pct"]
            summary.append([*key,metric,*pct.quantile([.25,.5,.75]),x.median(),
                            (x< -TOL).sum(),(x.abs()<=TOL).sum(),(x>TOL).sum()])
    summary=pd.DataFrame(summary,columns=["algorithm","comparison","weight","calipers","metric",
        "q25_pct","median_pct","q75_pct","median_change","fewer_or_shorter","same","more_or_longer"])
    summary.to_csv(OUT/"summary.csv",index=False)
    def save(fig,name):
        for ext in ("pdf","png"):
            fig.savefig(OUT/f"{name}.{ext}",dpi=220,bbox_inches="tight")
        plt.close(fig)

    colors=["#27648a","#bd5b28"]
    fig,axes=plt.subplots(2,2,figsize=(10,6.2),sharex="col",sharey=True)
    fig.subplots_adjust(left=.18,right=.97,top=.80,bottom=.16,wspace=.14,hspace=.35)
    for i,w in enumerate((1,5)):
        for j,metric in enumerate(COLS):
            ax=axes[i,j]
            ax.axvline(0,color=".56",ls="--",lw=1)
            for index,a in enumerate(SOLVERS):
                for c in (0,1):
                    row=summary.query("comparison=='weight' and algorithm==@a and weight==@w and calipers==@c and metric==@metric").iloc[0]
                    ax.errorbar(row.median_pct,index+(-.13 if c==0 else .13),
                                xerr=[[row.median_pct-row.q25_pct],[row.q75_pct-row.median_pct]],
                                fmt=["o","s"][c],color=colors[c],capsize=3,ms=5)
            ax.set(yticks=range(4), yticklabels=LABELS,ylim=(3.5,-.5),
                   title=f"{TITLES[j]}   |   weight {w} vs 0")
            ax.grid(axis="x",alpha=.16)
            if i==1:
                ax.set_xlabel("Paired change (%)")
    fig.text(.035,.96,"Does penalizing turns change the route?",fontsize=17,weight="bold")
    fig.legend([Line2D([],[],marker=m,color=c,ls="") for m,c in zip(["o","s"],colors)],
               ["Four fixed angles","Four fixed angles + calipers"],loc="upper center",
               bbox_to_anchor=(.54,.93),ncol=2,frameon=False)
    fig.text(.035,.03,"Each marker is a median over 30 maps. Bars span the middle 50%. Each comparison holds the angle policy fixed.")
    save(fig,"turn_weight_effects")

    schemes = [
        ("calipers", [(w, 1, f"Weight {w}") for w in (0, 1, 5)],
         "How many maps change when calipers is enabled?",
         "Reference: four fixed angles at the same turning weight.", "calipers_effects"),
        ("weight", [(w, c, f"Weight {w} | " + ("with calipers" if c else "fixed angles"))
                    for w in (1, 5) for c in (0, 1)],
         "How many maps change when the turning weight increases?",
         "Reference: weight zero with the same angle policy.", "turn_weight_counts"),
    ]
    colors=["#287d73","#e0e4e6","#be6434"]
    for comparison, cases, heading, reference, filename in schemes:
        fig,axes=plt.subplots(2,len(cases),figsize=(3.5*len(cases)+1.5,6.5),sharey=True)
        fig.subplots_adjust(left=.13,right=.98,top=.78,bottom=.14,wspace=.13,hspace=.43)
        for i,metric in enumerate(COLS):
            for j,(w,c,case_label) in enumerate(cases):
                ax=axes[i,j]
                for index,a in enumerate(SOLVERS):
                    row=summary.query("comparison==@comparison and algorithm==@a and weight==@w and calipers==@c and metric==@metric").iloc[0]
                    left=0
                    for value,color,ink in zip(row[["fewer_or_shorter","same","more_or_longer"]],colors,["white","#333333","white"]):
                        if value:
                            ax.barh(index,value,left=left,color=color,height=.7)
                            ax.text(left+value/2,index,str(value),ha="center",va="center",color=ink,fontsize=9)
                        left+=value
                ax.set(yticks=range(4),yticklabels=LABELS,ylim=(3.5,-.5),xlim=(0,30),
                       xticks=[0,10,20,30],title=f"{TITLES[i]}\n{case_label}")
                if i==1:
                    ax.set_xlabel("Maps")
        fig.text(.035,.96,heading,fontsize=17,weight="bold")
        fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,["Fewer turns / shorter","Same","More turns / longer"])],
                   loc="upper center",bbox_to_anchor=(.54,.925),ncol=3,frameon=False)
        fig.text(.035,.025,reference+" Each map counts once. ACO uses the median of three paired seed differences.")
        save(fig,filename)


if __name__=="__main__":
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"]=cfg
        main()
