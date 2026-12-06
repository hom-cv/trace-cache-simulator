"""Three chart sets comparing cache policies per epoch at the existing detail budget."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,PercentFormatter
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);out=p.parse_args().directory
r=json.loads((out/'epoch-metrics.json').read_text());epochs=r['epochs'];policies=r['policies']
colors={'LRU':'#2474b5','LFU':'#e7902a','COST':'#28844b','SIZE':'#9662b0'}
names={'LRU':'LRU','LFU':'LFU','COST':'Cost-aware','SIZE':'Size-aware'}
get=lambda p,e:next(x for x in r['rows'] if x['policy']==p and x['epoch']==e)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
sets=[('epoch-reuse','1 · Cache reuse and state reconstruction',[
 ('hits','Result hits · higher is better','Hits',1,'int'),
 ('hit_rate','Result hit rate · higher is better','Share of requests',1,'percent'),
 ('executions','Modeled command executions','Executions, including ancestor replay',1,'int'),
 ('suffix_replayed_calls','Extra ancestor calls to reconstruct state','Replayed ancestor commands',1,'int')]),
 ('epoch-costs','2 · Execution and sandbox costs',[
 ('modeled_service_work_ms','Total modeled service work · lower is better','Seconds',.001,'seconds'),
 ('tool_execution_ms','Command execution, including ancestor replay','Seconds',.001,'seconds'),
 ('snapshot_creation_ms','Snapshot creation work','Seconds',.001,'seconds'),
 ('snapshot_restore_ms','Snapshot restore work','Seconds',.001,'seconds')]),
 ('epoch-resources','3 · Sandbox lifecycle, eviction and storage',[
 ('snapshot_creations','Snapshot creations (including re-creations)','Creations',1,'int'),
 ('snapshot_restores','Sandbox restores','Restores',1,'int'),
 ('evictions','Graph nodes removed by subtree eviction','Evicted nodes',1,'int'),
 ('retained_bytes_epoch_end','Retained storage at epoch end','MiB · graph + snapshot archive proxy',1/2**20,'storage')])]
for filename,title,metrics in sets:
 fig,axs=plt.subplots(2,2,figsize=(14,8.5));fig.subplots_adjust(left=.08,right=.98,top=.78,bottom=.15,wspace=.22,hspace=.54)
 fig.suptitle(title,fontsize=22,fontweight='bold',y=.99)
 fig.text(.5,.93,'Same 1 GiB budget · cache persists across epochs · training + evaluation requests',ha='center',fontsize=12)
 for ax,(field,heading,ylabel,scale,kind) in zip(axs.flat,metrics):
  maximum=0
  for i,pol in enumerate(policies):
   vals=[get(pol,e)[field]*scale for e in epochs];maximum=max(maximum,max(vals))
   bars=ax.bar(np.arange(len(epochs))+(i-1.5)*.19,vals,width=.19,color=colors[pol],label=names[pol])
   labels=[f'{v*100:.1f}%' if kind=='percent' else (f'{v:.1f}' if kind in ['seconds','storage'] else str(round(v))) for v in vals]
   ax.bar_label(bars,labels=labels,padding=3,fontsize=8)
  ax.set_title(heading,fontsize=12,fontweight='bold',pad=14);ax.set_ylabel(ylabel,fontsize=10)
  ax.set_xticks(range(len(epochs)),[f'Epoch {e}' for e in epochs]);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
  if kind=='storage':
   ax.axhline(1024,color='#555',ls='--',lw=1);ax.set_ylim(0,1180);ax.text(2.48,1040,'1 GiB budget',ha='right',fontsize=8)
  elif kind=='percent':ax.set_ylim(0,.5)
  else:ax.set_ylim(0,max(1,maximum)*1.3)
  if kind=='percent':ax.yaxis.set_major_formatter(PercentFormatter(1))
  if kind=='int':ax.yaxis.set_major_locator(MaxNLocator(integer=True))
 handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.89),ncol=4,frameon=False)
 fig.text(.08,.065,'Observed model versions: epoch 1, v0 → v0 (update skipped); epoch 2, v0 → v1; epoch 3, v1 → v1 (update skipped).\n39 / 44 / 39 tool requests per epoch. Same four observed snapshot candidates; immediate eviction.\nReplay estimates, not policy-specific RL training runs or end-to-end speedups. Storage is not RAM; ties are shown explicitly.',fontsize=10,color='#475569')
 for ext in ['png','pdf','svg']:fig.savefig(out/f'{filename}.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
print('Created epoch-reuse, epoch-costs, epoch-resources in PNG/PDF/SVG')
