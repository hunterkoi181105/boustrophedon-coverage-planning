"""Paired comparisons of deterministic heuristics in the two-angle held-out run."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
cfg=TemporaryDirectory()
os.environ['MPLCONFIGDIR']=cfg.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcdefaults()
plt.rcParams.update({'text.usetex':False,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#183448','axes.labelcolor':'#183448','axes.titlecolor':'#183448','xtick.major.size':0,'ytick.major.size':0})
root=Path(__file__).resolve().parents[1]/'results/ac300_heldout_balanced_tree_tuned_aco'
out=root/'figures'
names=['TSP greedy','TSP 2-opt','GTSP heuristic']
colors=['#406e95','#c16b23','#815394']
d=pd.read_csv(root/'runs.csv')
frames=[]
for a in ['tsp-greedy','tsp-2opt','gtsp']:
    t=d[(d.algorithm==a)&(d.seed==0)].set_index('map',verify_integrity=True).sort_index()
    assert len(t)==270 and t.status.eq('ok').all() and t.turn_weight.eq(0).all() and t.candidate_angles_deg.eq('[90.0, 0.0]').all()
    assert np.allclose(t.total_length,t.transit_length+t.service_length)
    frames.append(t)
g,o,h=frames
assert g.num_cells.equals(o.num_cells) and g.num_cells.equals(h.num_cells)
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(out/(name+'.'+ext),bbox_inches='tight',dpi=260,pad_inches=.13)
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4.35),sharey=True)
fig.subplots_adjust(wspace=.15,bottom=.19,top=.79)
for ax,ref,name in zip(axes,[g,o],names):
    ax.set_title('GTSP heuristic vs. '+name,loc='left',weight='bold',pad=25)
    ax.text(0,1.035,f'Median route reduction: {100*(1-h.total_length/ref.total_length).median():.2f}%',transform=ax.transAxes)
    for i,(col,c) in enumerate(zip(['total_length','transit_length','service_length'],['#815394','#216f88','#bf6926'])):
        v=ref[col]-h[col]
        ax.scatter(i+np.random.default_rng(i).uniform(-.19,.19,len(v)),v,color=c,s=9,alpha=.34,lw=0)
        ax.boxplot(v,positions=[i],widths=.42,showfliers=False,patch_artist=True,boxprops=dict(facecolor=c+'18',edgecolor=c),medianprops=dict(color='#162f41',lw=2),whiskerprops=dict(color=c),capprops=dict(color=c))
        ax.text(i,.98,f'{v.median():,.1f} m',va='top',ha='center',transform=ax.get_xaxis_transform(),weight='bold',color=c)
    ax.set_xticks(range(3),['Total route','Transit','Service'])
    ax.axhline(0,ls='--',color='#69798a',lw=.9)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
lo,hi=axes[0].get_ylim()
axes[0].set_ylim(lo,hi+.12*(hi-lo))
axes[0].set_ylabel('Distance saved by GTSP (m)')
fig.text(.07,.025,'Each dot represents one map. Labels show paired medians. Positive values indicate shorter distances for GTSP.',size=9)
save(fig,'gtsp_distance_savings')
fig,axes=plt.subplots(1,2,figsize=(10,4.3))
fig.subplots_adjust(wspace=.29,bottom=.19,top=.76)
for ax,k,title,unit in zip(axes,['total_length','planning_seconds'],['Route length','Planning time'],['Distance (m)','Time (s, log scale)']):
    for f,c in zip(frames,colors):
        ax.scatter(f.num_cells,f[k],s=10,alpha=.26,lw=0,color=c)
        group=f.groupby('num_cells')[k].median()
        ax.plot(group.index,group.values,color=c,lw=1.65)
    ax.set_title(title,loc='left',weight='bold')
    ax.set_ylabel(unit)
    ax.set_xlabel('Decomposed cells per map')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
axes[1].set_yscale('log')
fig.legend(handles=[Line2D([],[],color=c,label=n,lw=2.4) for c,n in zip(colors,names)],loc='upper center',ncol=3,frameon=False)
fig.text(.5,.014,'Dots show individual maps. Lines connect medians at each observed cell count.',ha='center',size=9)
save(fig,'heuristic_length_runtime_by_cells')
