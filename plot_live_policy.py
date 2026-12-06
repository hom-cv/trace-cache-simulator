"""Measured-cost live-trace policy replay figures."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
COLORS={'LRU':'#2474b5','LFU':'#d97620','COST':'#28844b','SIZE':'#9662b0'}
NAMES={'LRU':'LRU','LFU':'LFU','COST':'Cost-aware','SIZE':'Size-aware'}
def plot_report(r,out):
 caps=sorted({s['capacity'] for s in r['summaries']});policies=r['policies'];cap=r['detail_capacity']
 chosen=[next(s for s in r['summaries'] if s['policy']==p and s['capacity']==cap) for p in policies]
 baseline=chosen[0]['no_cache_tool_work_ms']/1000
 def label(c):return 'Off' if not c else ('16 KiB' if c==16384 else f'{c/2**30:g} GiB')
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f6f8fb','savefig.facecolor':'#f6f8fb'})
 fig,axs=plt.subplots(2,2,figsize=(14,9));fig.subplots_adjust(hspace=.45,wspace=.25,top=.86,bottom=.16)
 fig.suptitle('TVCache policy comparison · live three-epoch trace',fontsize=20,fontweight='bold',y=.98)
 fig.text(.5,.93,'122 requests · measured execution, snapshot creation and restore costs · CPU replay only',ha='center',fontsize=12)
 styles=['-','--','-.',':'];markers=['o','s','^','D']
 for idx,p in enumerate(policies):
  series=[next(s for s in r['summaries'] if s['policy']==p and s['capacity']==c) for c in caps]
  for ax,ys in [(axs[0,0],[s['hit_rate'] for s in series]),(axs[0,1],[s['modeled_service_work_ms']/1000 for s in series])]:
   ax.plot(range(len(caps)),ys,color=COLORS[p],label=NAMES[p],ls=styles[idx],marker=markers[idx],markersize=7-idx*.7,markerfacecolor='none',lw=1.6)
 for ax in axs[0]:
  ax.set_xticks(range(len(caps)),[label(c) for c in caps],rotation=35,ha='right');ax.set_xlabel('Graph + snapshot archive budget');ax.grid(alpha=.18);ax.legend(fontsize=9)
 axs[0,0].set_title('A   Result hit rate across budgets',loc='left',fontweight='bold');axs[0,0].set_ylabel('Result hit rate');axs[0,0].yaxis.set_major_formatter(PercentFormatter(1))
 axs[0,1].axhline(baseline,color='#333333',ls='--',lw=1);axs[0,1].text(len(caps)-1,baseline+12,'No-cache estimate',ha='right',fontsize=9)
 axs[0,1].set_title('B   Total modeled service work · lower is better',loc='left',fontweight='bold');axs[0,1].set_ylabel('Seconds (additive work, not elapsed RL time)')
 ax=axs[1,0];hits=[s['hits'] for s in chosen];miss=[s['misses'] for s in chosen]
 ax.bar(range(4),hits,color='#118477',label='Hit');ax.bar(range(4),miss,bottom=hits,color='#dfe4eb',label='Miss')
 for i,s in enumerate(chosen):ax.text(i,s['requests']+3,f"{s['hits']} hits\n{s['misses']} misses",ha='center',fontsize=9)
 ax.set_xticks(range(4),[NAMES[p] for p in policies]);ax.set_ylim(0,158);ax.set_ylabel('Requests');ax.legend(frameon=False,loc='upper center',ncol=2);ax.set_title(f'C   Hit / miss counts at {label(cap)}',loc='left',fontweight='bold')
 ax=axs[1,1];bottom=[0.]*4
 for field,name,color in [('tool_execution_ms','Tool + ancestor execution','#7299bd'),('snapshot_creation_ms','Snapshot creation','#dc9a5e'),('snapshot_restore_ms','Restore','#75ad83')]:
  vals=[s['service_work'][field]/1000 for s in chosen];ax.bar(range(4),vals,bottom=bottom,color=color,label=name);bottom=[x+y for x,y in zip(bottom,vals)]
 for i,v in enumerate(bottom):ax.text(i,v+5,f'{v:.1f}s',ha='center')
 ax.axhline(baseline,color='#333333',ls='--',label=f'No-cache estimate: {baseline:.1f}s');ax.set_ylim(0,baseline*1.5);ax.legend(frameon=False,fontsize=9,loc='upper center')
 ax.set_xticks(range(4),[NAMES[p] for p in policies]);ax.set_ylabel('Modeled service work (seconds)');ax.set_title(f'D   Cost breakdown at {label(cap)}',loc='left',fontweight='bold')
 for ax in axs[1]:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
 fig.text(.08,.055,'Same four observed snapshot candidates and immediate eviction for all policies. Archive bytes are a storage proxy, not RAM.\nCreation uses prefix measurements; restore uses snapshot medians (task median for never-restored snapshots). Fixed trace schedule.\nExcludes inference, verification, fresh-container startup, lookup and deletion. No end-to-end speedup claim.',fontsize=10,color='#475569')
 for ext in ['png','pdf','svg']:fig.savefig(out/f'policy-comparison.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args();plot_report(json.loads((a.directory/'comparison.json').read_text()),a.directory)
