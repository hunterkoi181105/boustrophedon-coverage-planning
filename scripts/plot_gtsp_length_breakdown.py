"""Signed route-length decomposition for the original two-angle held-out maps."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]/"results/ac300_heldout_balanced_tree_tuned_aco"
d=pd.read_csv(root/"gtsp_exact_gap.csv")
runs=pd.read_csv(root/"runs.csv")
runs=runs[(runs.seed==0)&(runs.status=="ok")&runs.algorithm.isin(["gtsp","gtsp-exact"])]
assert len(d)==d["map"].nunique()==30
assert set(d["map"])==set(runs.loc[runs.algorithm=="gtsp-exact","map"])
pairs=runs[runs["map"].isin(d["map"])]
assert pairs.turn_weight.eq(0).all() and pairs.candidate_angles_deg.eq("[90.0, 0.0]").all()
cols=["service_length","transit_length","total_length"]
for a,prefix in [("gtsp","heuristic"),("gtsp-exact","exact")]:
    x=pairs[pairs.algorithm==a].set_index("map").loc[d["map"]]
    for c in cols:
        np.testing.assert_allclose(d[prefix+"_"+c],x[c],rtol=0,atol=1e-7)
for c in cols:
    np.testing.assert_allclose(d["delta_"+c],d["heuristic_"+c]-d["exact_"+c],atol=1e-7)
np.testing.assert_allclose(d.delta_service_length+d.delta_transit_length,d.delta_total_length,atol=1e-7)
d=d.sort_values(["num_cells","delta_total_length"],ascending=[True,False])
v=d[["delta_"+c for c in cols]].to_numpy()
print((v< -1e-7).sum(axis=0),(v>1e-7).sum(axis=0),v.mean(axis=0))
with TemporaryDirectory() as cfg:
    os.environ["MPLCONFIGDIR"]=cfg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"text.usetex":False,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    ink="#172f45"
    muted="#415e73"
    fig=plt.figure(figsize=(10.6,10.9))
    ax=fig.add_axes([.025,.063,.95,.80])
    ax.set_xlim(0,1060)
    ax.set_ylim(34.1,-2.15)
    ax.axis("off")
    fig.text(.036,.962,"Where does the GTSP heuristic add distance?",size=19,weight="bold",color=ink)
    fig.text(.036,.930,"Heuristic minus exact GTSP, in metres. Negative values mean the heuristic travelled less for that component.",size=11,color=muted)
    fig.text(.036,.893,"Mean across 30 maps",size=11,weight="bold",color=ink)
    fig.text(.28,.893,f"{v[:,0].mean():+.2f} m service   +   {v[:,1].mean():.2f} m transit   =   {v[:,2].mean():.2f} m extra distance".replace("-","−"),size=12,weight="bold",color=ink)
    starts=[128,430,783]
    zeros=[243,439,792]
    ends=[394,750,1040]
    colors=["#18796f","#c16421","#345b8a"]
    for i,(start,end,title) in enumerate(zip(starts,ends,["Service distance","Transit distance","Total difference"])):
        ax.text((start+end)/2,-1.60,title,ha="center",va="center",size=12,weight="bold",color=colors[i])
    for x,s in [(411,"+"),(766,"=")]:
        ax.text(x,-1.60,s,ha="center",va="center",weight="bold",size=16,color=ink)
    ax.text(10,-1.60,"Map",weight="bold",size=11,color=ink,va="center")
    for group in [4,7]:
        ids=np.flatnonzero(d.num_cells.values==group)
        offset=0 if group==4 else 1.65
        top=ids[0]+offset+.4
        ax.axhspan(top-.52,top+.52,color="#e6eef4",lw=0)
        ax.text(10,top,f"{group} cells    /    {len(ids)} maps",va="center",weight="bold",size=10,color=ink)
        for j,k in enumerate(ids):
            y=top+1.12+j
            if j%2==1:
                ax.axhspan(y-.5,y+.5,color="#f4f7f9",lw=0)
            ax.text(10,y,d.iloc[k]["map"],size=9.6,va="center",color=ink)
            for i,(zero,end,val) in enumerate(zip(zeros,ends,v[k])):
                ax.barh(y,1.16*val,left=zero,height=.52,color=colors[i])
                ax.text(end,y,(f"{val:+.2f}" if abs(val)>.005 else "0.00").replace("-","−"),ha="right",va="center",size=9.6,color=ink,weight="bold" if i==2 else "normal")
        for z in zeros:
            ax.vlines(z,top+.64,top+len(ids)+.61,color="#8ba0af",lw=.8)
    fig.text(.035,.045,"Service covers the sweep paths inside cells. Transit connects the sweeps and includes travel to and from the depot.",size=10,color=muted)
    fig.text(.035,.024,"All bars use the same scale. Values are rounded independently. Fixed sweep angles 0° and 90°, with no turning penalty.",size=9.5,color=muted)
    for ext in ["png","pdf"]:
        fig.savefig(root/("gtsp_length_breakdown."+ext),dpi=300,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)
