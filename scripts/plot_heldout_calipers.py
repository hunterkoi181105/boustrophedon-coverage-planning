"""Rebuild the four-angle AC300 figures from the repository root."""
import json
import os
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import plot_heldout_metrics as base

sys.path.insert(0, str(base.ROOT / "src"))
source = base.DEFAULT.with_name(base.DEFAULT.name + "_calipers_weight_0p5") / "runs.csv"
config = "AC300   ·   0°, 45°, 90°, 135° plus rotating calipers per cell   ·   Turn weight 0.5"
ink = "#19344a"
algs = ["tsp-greedy", "tsp-2opt", "gtsp", "aco"]
colors = [base.COLORS[i] for i in (0,1,3,2)]


def gaps(d):
    from coverage_planning.pipeline import Config, plan
    from coverage_planning.planners.gtsp import optimize_states
    from coverage_planning.transitions import VisibilityRouter
    from coverage_planning.costs import CostModel
    rows = []
    for m, exact in d.xs("gtsp-exact",level="algorithm").iterrows():
        h = d.loc[m,"gtsp"]
        run = plan(base.ROOT / "benchmarks/ac300_full" / (m+".json"),
                   Config(algorithm="tsp-greedy", angles=(90,0,45,135), cell_calipers=True, turn_weight=.5))
        assert np.isclose(run.metrics["objective"], d.loc[m,"tsp-greedy"].objective, rtol=1e-9)
        order = json.loads(h.selected_cell_order)
        _, fixed = optimize_states(order,run.model)
        e = exact.objective
        assert e-1e-7 <= fixed <= h.objective+1e-7
        rows.append([m,int(h.num_cells),h.objective,fixed,e,100*(h.objective-fixed)/e,
                     100*(fixed-e)/e,100*(h.objective-e)/e])
        CostModel.edge.cache_clear()
        VisibilityRouter.path.cache_clear()
    return pd.DataFrame(rows,columns=["map","cells","heuristic","fixed_order","exact",
           "sweep_gap_pct","order_gap_pct","gap_pct"]).sort_values(["cells","gap_pct"],ascending=[True,False])


def draw_gap(g):
    fig,ax=plt.subplots(figsize=(7.6,8.6))
    fig.subplots_adjust(left=.17,right=.91,bottom=.1,top=.85)
    fig.text(.04,.96,"GTSP heuristic gap on 30 held-out maps",weight="bold",size=16)
    fig.text(.04,.92,config,size=10)
    y=np.arange(len(g))
    ax.barh(y,g.sweep_gap_pct,color="#11797b",label="Sweep choice at fixed order")
    ax.barh(y,g.order_gap_pct,left=g.sweep_gap_pct,color="#ce722b",label="Remaining cell-order gap")
    for i,v in enumerate(g.gap_pct):
        ax.annotate(f"{abs(v):.2f}%",(max(v,0),i),xytext=(4,0),textcoords="offset points",va="center",size=8)
    ax.set_yticks(y,g["map"],fontsize=8)
    ax.set_ylim(len(g)-.4,-.6)
    ax.set_xlim(0,g.gap_pct.max()*1.15)
    ax.axhline((g.cells==4).sum()-.5,color=".6",lw=.8)
    ax.set_xlabel("Weighted objective gap relative to exact GTSP (%)")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1),ncol=2,frameon=False)
    ax.grid(axis="x",alpha=.15)
    fig.text(.04,.023,"Top group: 4 cells (18 maps)     /     Bottom group: 7 cells (12 maps)     ·     Objective = length + 0.5 × total absolute turn angle (rad)",size=8)
    save(fig,"gtsp_exact_gap")


def spread_plot():
    fig,axes=plt.subplots(2,3,figsize=(12,7.2))
    fig.subplots_adjust(left=.085,right=.98,bottom=.16,top=.76,wspace=.38,hspace=.68)
    fig.text(.085,.965,"How much do three ACO seeds change the result on the same map?",size=17,weight="bold",va="top")
    fig.text(.085,.91,"Spread is 100 × (maximum − minimum) / minimum across seeds 0, 1 and 2 on each map. Zero means all three agree.",size=10,va="top")
    groups=[cells<=8,(cells>8)&(cells<=20),(cells>20)&(cells<=40),cells>40]
    spread=base.relative(seeds.max(axis=0),seeds.min(axis=0))
    pd.DataFrame(spread,index=maps,columns=base.METRICS).to_csv(out/"aco_seed_spread.csv",index_label="map")
    for j,(ax,title) in enumerate(zip(axes.flat,base.METRICS.values())):
        ax.set_title(title.split(" (")[0],loc="left",weight="bold",size=12)
        for i,mask in enumerate(groups):
            lo,mid,hi=np.nanpercentile(spread[mask,j],[25,50,75])
            ax.errorbar(i,mid,yerr=[[mid-lo],[hi-mid]],fmt="o",color="#007971",capsize=3)
        ax.axhline(0,ls="--",color=".55",lw=.8)
        ax.set_xticks(range(4),[f"{l}\n{m.sum()} maps" for l,m in zip(["≤8","9–20","21–40","41+"],groups)])
        ax.set_xlim(-.5,3.5)
        ax.set_ylabel("Seed spread (%)")
        ax.grid(axis="y",alpha=.15)
    fig.text(.5,.075,"Decomposed cells per map",ha="center",size=11)
    fig.text(.085,.025,"Markers show group medians. Bars span the middle 50% of maps. Planning time includes wall-clock variation between runs.")
    save(fig,"aco_seed_effects")


def boxes(name,title,unit,series,counts):
    fig,axes=plt.subplots(1,len(counts),figsize=(12 if len(counts)>1 else 8,5.6),sharey=True,squeeze=False)
    fig.subplots_adjust(left=.11,right=.98,top=.74,bottom=.17,wspace=.1)
    fig.text(.045,.925,title+" across 270 held-out maps",size=17,weight="bold",color=ink)
    fig.text(.045,.855,config,size=10.5,color="#45647d")
    for ax,n in zip(axes.flat,counts):
        if len(counts)>1:
            ax.set_title("A   TSP and heuristic GTSP" if n==3 else "B   All four heuristics",loc="left",weight="bold",color=ink,size=12)
        for i,a in enumerate(algs[:n]):
            v=series[a]
            ax.scatter(i+np.random.default_rng(i).uniform(-.23,.23,len(v)),v,s=8,color=colors[i],alpha=.38,lw=0)
            ax.boxplot(v,positions=[i],widths=.43,showfliers=False,patch_artist=True,
                       boxprops=dict(facecolor=colors[i]+"20",edgecolor=ink),medianprops=dict(color=ink,lw=1.7),
                       whiskerprops=dict(color=ink),capprops=dict(color=ink))
            ax.text(i,.97,f"{np.median(v):,.2f}"+("%" if unit=="%" else ""),transform=ax.get_xaxis_transform(),ha="center",va="top",color=ink,weight="bold")
        ax.set_xticks(range(n),[base.NAMES[a] for a in algs[:n]])
        ax.spines[["left","bottom"]].set_visible(False)
        ax.tick_params(length=0,colors=ink,pad=6)
        ax.grid(axis="y",color="#dce5ea")
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter("{x:,.0f}")
    lo,hi=axes[0,0].get_ylim()
    axes[0,0].set_ylim(0 if unit=="%" else lo,hi+.12*(hi-lo))
    axes[0,0].set_ylabel(f"{title} ({unit})",color=ink,size=11)
    fig.text(.045,.04,"Each dot represents one map. Boxes show the middle 50%. Labels show medians."+(" ACO uses the median of three seeds." if 4 in counts else ""),size=9,color=ink)
    save(fig,name)


if __name__=="__main__":
    out=source.parent/(sys.argv[1] if len(sys.argv)>1 else "figures")
    maps,cells,seeds,values=base.load(source)
    data=pd.read_csv(source).query("status == 'ok'")
    assert (data.turn_weight==.5).all() and np.allclose(data.objective,data.total_length+.5*data.absolute_turn_angle_rad)
    d=data.query("seed == 0").set_index(["map","algorithm"])
    g=gaps(d)
    print(g.groupby("cells").gap_pct.agg(["size","median","max"]),flush=True)
    with TemporaryDirectory() as cfg:
        os.environ["MPLCONFIGDIR"]=cfg
        base.render(source,out)
        import matplotlib.pyplot as plt
        def save(fig,name):
            for ext in ("png","pdf"):
                fig.savefig(out/f"{name}.{ext}",dpi=240,bbox_inches="tight")
            plt.close(fig)
        g.to_csv(out/"gtsp_exact_gap.csv",index=False)
        draw_gap(g)
        spread_plot()
        for name,title,unit,j,counts in [("heuristic_path_length","Path length","m",0,[4]),
                ("heuristic_path_length_three","Path length","m",0,[3]),
                ("heuristic_overlap_excess","Overlap excess","%",5,[3,4])]:
            boxes(name,title,unit,{a:v[:,j] for a,v in values.items()},counts)
        summary=data.groupby(["map","algorithm"])[[*base.METRICS,"objective","absolute_turn_angle_rad"]].median()
        summary.to_csv(out/"per_map_metrics.csv")
        print(summary.groupby(level=1).median().to_string())
