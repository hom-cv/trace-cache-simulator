"""Focused, explicitly relative policy comparisons; use existing sweep only."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

p=argparse.ArgumentParser();p.add_argument('directory',type=Path);out=p.parse_args().directory
r=json.loads((out/'comparison.json').read_text())
policies=['LRU','LFU','COST','SIZE'];names=['LRU · reference','LFU','Cost-aware','Size-aware']
# Show exactly the tested budgets with a difference in either metric, not selected winners.
caps=sorted(c for c in {s['capacity'] for s in r['summaries']} if len({(s['hits'],round(s['modeled_service_work_ms'],6)) for s in r['summaries'] if s['capacity']==c})>1)
get=lambda pol,c:next(s for s in r['summaries'] if s['policy']==pol and s['capacity']==c)
hits=np.array([[get(pol,c)['hits']-get('LRU',c)['hits'] for c in caps] for pol in policies])
savings=np.array([[100*(get('LRU',c)['modeled_service_work_ms']-get(pol,c)['modeled_service_work_ms'])/get('LRU',c)['modeled_service_work_ms'] for c in caps] for pol in policies])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'figure.facecolor':'#f6f8fb','savefig.facecolor':'#f6f8fb'})
fig,axs=plt.subplots(1,2,figsize=(14,8.4));fig.subplots_adjust(top=.78,bottom=.30,left=.15,right=.97,wspace=.36)
fig.suptitle('Where the cache policies differ',fontsize=24,fontweight='bold',y=.98)
fig.text(.5,.91,'Every tested budget with a performance difference · compared with LRU at the same budget',ha='center',fontsize=12)
fig.text(.5,.865,'Teal = improvement over LRU    |    Orange = worse    |    White = tie',ha='center',fontsize=12,color='#475569')
for idx,(ax,values,title,units) in enumerate(zip(axs,[hits,savings],['Result reuse','Total modeled service work'],['Extra hits vs LRU','Work reduction vs LRU (%)'])):
 limit=max(1,float(abs(values).max()))
 im=ax.imshow(values,cmap='BrBG',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto',alpha=.82)
 ax.set_xticks(range(len(caps)),[f'{c/2**30:g} GiB' for c in caps]);ax.set_yticks(range(4),names)
 ax.set_xlabel('Graph + snapshot archive budget',labelpad=10);ax.set_title(title,fontsize=17,fontweight='bold',pad=16)
 for i,pol in enumerate(policies):
  for j,c in enumerate(caps):
   s=get(pol,c);v=values[i,j]
   if idx==0:
    label=f"{s['hits']} hits\n"+('reference' if pol=='LRU' else ('same as LRU' if v==0 else f'{v:+.0f} vs LRU'))
   else:
    label=f"{s['modeled_service_work_ms']/1000:.1f}s\n"+('reference' if pol=='LRU' else ('same as LRU' if abs(v)<1e-8 else f'{abs(v):.1f}% '+('less work' if v>0 else 'more work')))
   ax.text(j,i,label,ha='center',va='center',fontsize=12,fontweight='normal',color='white' if abs(v)>limit*.68 else '#1e293b')
 ax.set_xticks(np.arange(-.5,len(caps),1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True);ax.grid(which='minor',color='white',linewidth=3);ax.tick_params(which='minor',bottom=False,left=False)
 for sp in ax.spines.values():sp.set_visible(False)
fig.text(.08,.12,'Cost-aware has more hits than LFU at 0.75 and 1 GiB, but ties its modeled work.\nAt 0.75 GiB, LRU uses the least modeled work despite having fewer hits than cost-aware.',fontsize=12,fontweight='bold',color='#334155')
fig.text(.08,.035,'All four policies tie at the other tested budgets (≤0.25 GiB and ≥1.5 GiB); the full sweep is retained.\n122 requests; same four observed snapshot candidates. Work includes tool execution, snapshot creation and restoration.\nStorage is an archive-byte proxy, not RAM. Modeled additive work is not measured end-to-end RL speedup.',fontsize=10,color='#475569')
for ext in ['png','pdf','svg']:fig.savefig(out/f'policy-differences.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
print(out/'policy-differences.png')
