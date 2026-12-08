"""Compare service metrics against the shared fixed-state TSP baseline."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]/'results/ac300_heldout_balanced_tree_tuned_aco'
out=root/'figures'/'heuristic_coverage_tradeoffs'
d=pd.read_csv(root/'runs.csv')
cols=['coverage_percent','lane_reversal_count','overlap_excess_percent']
def read(a):
    t=d[(d.algorithm==a)&(d.seed==0)].set_index('map',verify_integrity=True).sort_index()
    assert len(t)==270 and t.status.eq('ok').all() and t.turn_weight.eq(0).all() and t.candidate_angles_deg.eq('[90.0, 0.0]').all()
    return t[['num_cells']+cols]
g,o,h=map(read,['tsp-greedy','tsp-2opt','gtsp'])
np.testing.assert_allclose(g,o,atol=1e-8,rtol=0)
assert g.index.equals(o.index) and g.num_cells.equals(h.num_cells)
delta=h[cols]-g[cols]
delta.insert(0,'num_cells',g.num_cells)
delta.to_csv(out.with_suffix('.csv'))
with TemporaryDirectory() as cfg:
    os.environ['MPLCONFIGDIR']=cfg
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    ink='#193448'
    plt.rcParams.update({'text.usetex':False,'pdf.fonttype':42,'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0})
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.15))
    fig.subplots_adjust(left=.07,right=.986,bottom=.24,top=.78,wspace=.35)
    for ax,c,title,unit,fmt in zip(axes,cols,['Coverage','Lane reversals','Excess overlap'],['Percentage points','Number of reversals','Percentage points'],['+.4f','+.0f','+.2f']):
        v=delta[c]
        ax.set_title(title,loc='left',weight='bold',size=13,pad=27)
        ax.text(0,1.043,f'Median difference: {v.median():{fmt}}'+(' pp' if c!=cols[1] else ''),transform=ax.transAxes,fontsize=10)
        ax.axhline(0,color='#395269',lw=1,ls='--')
        ax.scatter(g.num_cells,v,s=15,lw=0,color='#805399',alpha=.48)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4ebee')
        ax.spines[:].set_visible(False)
        ax.set_ylabel(unit)
        ax.set_xticks(range(10,61,10))
        ax.set_xlim(1,67)
        ax.margins(y=.08)
    fig.text(.52,.114,'Decomposed cells per map',ha='center',size=11)
    fig.text(.07,.02,'Each dot shows GTSP heuristic minus TSP on one map. Both TSP planners gave the same values. The dashed line marks equality.',size=10)
    for ext in ['.pdf','.png']:
        fig.savefig(out.with_suffix(ext),bbox_inches='tight',pad_inches=.12,dpi=300)
    plt.close(fig)
