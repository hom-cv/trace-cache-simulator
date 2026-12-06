"""Grouped bars for all budgets where measured-cost replay policies differ."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path(__file__).resolve().parent/'results/live-3epoch-four-policy'
r=json.loads((out/'comparison.json').read_text())
policies=['LRU','LFU','COST','SIZE'];names=['LRU','LFU','Cost-aware','Size-aware'];colors=['#2474b5','#e7902a','#28844b','#9662b0']
caps=sorted(c for c in {s['capacity'] for s in r['summaries']} if len({(s['hits'],round(s['modeled_service_work_ms'],6)) for s in r['summaries'] if s['capacity']==c})>1)
get=lambda p,c:next(s for s in r['summaries'] if s['policy']==p and s['capacity']==c)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axs=plt.subplots(1,2,figsize=(14,5.8));x=np.arange(len(caps));width=.19
for i,(p,n,color) in enumerate(zip(policies,names,colors)):
 positions=x+(i-1.5)*width
 for ax,values,fmt in [(axs[0],[get(p,c)['hits'] for c in caps],'{:.0f}'),(axs[1],[get(p,c)['modeled_service_work_ms']/1000 for c in caps],'{:.0f}')]:
  bars=ax.bar(positions,values,width,label=n,color=color)
  ax.bar_label(bars,labels=[fmt.format(v) for v in values],padding=4,fontsize=10)
axs[0].set_title('Cache hits — higher is better',fontweight='bold',pad=15);axs[0].set_ylabel('Hits out of 122 tool calls');axs[0].set_ylim(0,46)
axs[1].set_title('Modeled work — lower is better',fontweight='bold',pad=15);axs[1].set_ylabel('Tool + snapshot + restore work (seconds)');axs[1].set_ylim(0,700)
for ax in axs:
 ax.set_xticks(x,[f'{c/2**30:g} GiB' for c in caps]);ax.set_xlabel('Cache storage budget',labelpad=10);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.suptitle('LRU vs LFU vs cost-aware vs size-aware',fontsize=21,fontweight='bold',y=.99)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=4,frameon=False)
fig.subplots_adjust(top=.76,bottom=.23,wspace=.25,left=.07,right=.98)
fig.text(.07,.055,'Shown: all tested budgets where policies differ; other tested budgets tie. Same trace and snapshot eligibility for every policy.\nBudget counts graph + snapshot archive bytes, not RAM. Work is a replay estimate, not measured end-to-end RL time.',fontsize=10,color='#475569')
for ext in ['png','pdf','svg']:fig.savefig(out/f'policy-bars.{ext}',dpi=180,bbox_inches='tight')
print(out/'policy-bars.png')
