"""Trend lines plus causal work accounting; never separate identical series artificially."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent/'results/live-3epoch-four-policy'
r=json.loads((D/'epoch-metrics.json').read_text()); es=r['epochs']; ps=r['policies']
names={'LRU':'LRU','LFU':'LFU','COST':'Cost-aware','SIZE':'Size-aware'}
colors={'LRU':'#2474b5','LFU':'#e7902a','COST':'#28844b','SIZE':'#9662b0'}
def vals(p,k): return np.array([next(x[k] for x in r['rows'] if x['policy']==p and x['epoch']==e) for e in es])
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def save(fig,name):
 for ext in ('png','pdf','svg'):fig.savefig(D/f'{name}.{ext}',dpi=170,bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(13,9));fig.subplots_adjust(top=.86,bottom=.14,hspace=.43,wspace=.28)
fig.suptitle('How cache policies behave across epochs',fontsize=22,fontweight='bold',y=.98)
fig.text(.5,.925,'1 GiB budget • same trace and snapshot candidates • cache persists across epochs',ha='center')
for ax,(key,scale,cum,title,unit) in zip(axs.flat,[('hit_rate',100,False,'Result hit rate','Percent of requests'),('modeled_service_work_ms',.001,False,'Work charged within each epoch','Modeled seconds'),('hits',1,True,'Cumulative result hits','Hits'),('modeled_service_work_ms',.001,True,'Cumulative service work','Modeled seconds')]):
 groups=[]
 for p in ps:
  y=vals(p,key)*scale
  if cum:y=np.cumsum(y)
  group=next((g for g in groups if np.allclose(g[1],y)),None)
  if group:group[0].append(p)
  else:groups.append(([p],y))
 for i,(pols,y) in enumerate(groups):
  ax.plot(es,y,marker=['o','s','D'][i],ls=['-','--',':'][i],lw=2.5,ms=7,color=colors[pols[0]],label=' = '.join(names[p] for p in pols))
 ax.set(title=title,xlabel='Epoch',ylabel=unit,xticks=es);ax.set_ylim(bottom=0);ax.grid(alpha=.18);ax.legend(fontsize=9,loc='best')
fig.text(.08,.045,'Identical trajectories share one line and are labeled with “=”. Lines connect observed epoch totals; no smoothing.\n122 requests (39 / 44 / 39). Only epoch 2 changed model weights. Work includes execution, snapshot creation and restore.\nTrace replay estimates, not measured end-to-end training speedups; storage budget uses graph + archive bytes.',fontsize=10,color='#475569')
save(fig,'epoch-trends')
fig,axs=plt.subplots(1,3,figsize=(16,5.8));fig.subplots_adjust(top=.76,bottom=.25,wspace=.35)
fig.suptitle('Why the policies differ — and where they tie',fontsize=22,fontweight='bold',y=.98)
fig.text(.5,.90,'Same 1 GiB replay • cost-aware saves work versus LRU, but ties LFU',ha='center',fontsize=13)
# Exact additive explanation of all full-run work differences, localized to epoch 2.
ax=axs[0];base=vals('LRU','modeled_service_work_ms').sum()/1000;end=vals('COST','modeled_service_work_ms').sum()/1000
components=[(vals('COST',k).sum()-vals('LRU',k).sum())/1000 for k in ('tool_execution_ms','snapshot_creation_ms','snapshot_restore_ms')]
ax.bar(0,base,color=colors['LRU']);running=base
for i,d in enumerate(components,1):
 ax.bar(i,abs(d),bottom=min(running,running+d),color='#28844b' if d<0 else '#bd4f39');ax.text(i,max(running,running+d)+4,f'{d:+.1f}',ha='center',fontsize=10);running+=d
ax.bar(4,end,color=colors['COST']);ax.text(0,base+4,f'{base:.1f}',ha='center');ax.text(4,end+4,f'{end:.1f}',ha='center')
ax.set(xticks=range(5),xticklabels=['LRU','Tool\nwork','Snapshot\ncreation','Restore\nwork','Cost-\naware'],ylabel='Total modeled seconds',title='13.8% less total work than LRU',ylim=(0,325));ax.grid(axis='y',alpha=.18)
ax.tick_params(axis='x', labelsize=9)
# Additional hits are offset by ancestor execution.
ax=axs[1];x=np.arange(4);miss=[vals(p,'misses').sum() for p in ps];extra=[vals(p,'suffix_replayed_calls').sum() for p in ps]
ax.bar(x,miss,color=[colors[p] for p in ps]);ax.bar(x,extra,bottom=miss,color='#444',hatch='///',label='Ancestor replay')
for i,(m,a) in enumerate(zip(miss,extra)):ax.text(i,m+a+1,f'{int(m+a)}',ha='center')
ax.set(xticks=x,xticklabels=['LRU','LFU','Cost-\naware','Size-\naware'],ylabel='Modeled command executions',title='More hits ≠ fewer executions',ylim=(0,105));ax.legend(fontsize=9);ax.grid(axis='y',alpha=.18)
ax=axs[2];v=[vals(p,'evictions').sum() for p in ps];ax.bar(x,v,color=[colors[p] for p in ps])
for i,y in enumerate(v):ax.text(i,y+1,str(int(y)),ha='center')
ax.set(xticks=x,xticklabels=['LRU','LFU','Cost-\naware','Size-\naware'],ylabel='Graph nodes evicted',title='Cost-aware preserves more graph nodes',ylim=(0,68));ax.grid(axis='y',alpha=.18)
fig.text(.065,.07,'All work savings arise in epoch 2: LFU/cost-aware create 2 snapshots versus 4 for LRU/size-aware.\nCost-aware adds 3 result hits over LFU in epoch 3, but later re-executes 3 ancestors: both execute 86 commands overall.\nFewer evicted nodes describe retention, not an additional measured speedup. Size-aware ties LRU here. Replay estimates only.',fontsize=11,color='#475569')
save(fig,'policy-explanation')
print('Wrote epoch-trends and policy-explanation (PNG/PDF/SVG)')
