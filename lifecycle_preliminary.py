"""Offline lifecycle sensitivity; deletion durations remain explicitly unmeasured."""
import json,statistics,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).parent/'results/live-10epoch-four-policy';r=json.loads((D/'comparison.json').read_text());run=Path(r['trace'])
events=[json.loads(l) for f in run.glob('cache-events-*.jsonl') for l in f.read_text().splitlines()]
starts=[e for e in events if e['event']=='sandbox_start'];start_s=statistics.median(e['start_ms'] for e in starts)/1000
baseline=next(s for s in r['summaries'] if s['capacity']==0);nbase=baseline['counters']['fresh_environments'];base=baseline['modeled_service_work_ms']/1000+nbase*start_s
rows=[]
for s in r['summaries']:
 if s['capacity']!=2**30:continue
 c=s['counters'];containers=c['fresh_environments']+c['snapshot_restores'];adjusted=s['modeled_service_work_ms']/1000+c['fresh_environments']*start_s
 rows.append(dict(policy=s['policy'],original_work_s=s['modeled_service_work_ms']/1000,fresh_starts=c['fresh_environments'],restores=c['snapshot_restores'],containers_to_remove=containers,snapshot_images_to_remove=c['snapshot_creations'],startup_adjusted_work_s=adjusted,startup_adjusted_savings_percent=100*(1-adjusted/base)))
audit=dict(kind='preliminary offline sensitivity, not a new container benchmark',startup_samples=[dict(task=e['task_id'],start_ms=e['start_ms']) for e in starts],pooled_startup_estimate_s=start_s,baseline_fresh_starts=nbase,baseline_startup_adjusted_work_s=base,measured_container_deletion_samples=0,measured_snapshot_deletion_samples=0,observed_successful_container_removals=sum(e['event']=='sandbox_delete' and e['exit_code']==0 for e in events),rows=rows,assumptions=['Only two fresh-start samples, one per task; pooled median is a preliminary estimate. Fixture copy/setup excluded from startup timing.', 'Restore startup is already charged; never add fresh-start cost to restores.', 'One teardown per modeled fresh/restored container; one image deletion per snapshot creation, including orphans and final cleanup. Operation counts are estimates, not a simulated cleanup schedule.', 'Deletion parameters below are hypothetical, not measured. All lifecycle work is additive; overlap and critical-path wall time are not modeled.', 'Original conservative conflict exclusions and fixed observed snapshot eligibility remain unchanged. No-cache assumes one fresh container per trajectory.'])
(D/'lifecycle-preliminary.json').write_text(json.dumps(audit,indent=2)+'\n')
with (D/'lifecycle-preliminary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
colors={'LRU':'#2474b5','LFU':'#e7902a','COST':'#28844b','SIZE':'#9662b0'};names={'LRU':'LRU','LFU':'LFU','COST':'Cost-aware','SIZE':'Size-aware'}
fig,axs=plt.subplots(1,2,figsize=(13,5.6));fig.subplots_adjust(top=.76,bottom=.25,wspace=.27)
fig.suptitle('Could missing lifecycle costs change the result?',fontsize=21,fontweight='bold',y=.98)
fig.text(.5,.91,'Preliminary sensitivity at 1 GiB • includes a 1.986 s fresh-start estimate from two measured samples',ha='center')
x=np.linspace(0,20,81)
for row in rows:
 p=row['policy'];saving=base-row['startup_adjusted_work_s']
 axs[0].plot(x,saving+(nbase-row['containers_to_remove'])*x,label=names[p],color=colors[p],lw=2)
 axs[1].plot(x,saving-row['snapshot_images_to_remove']*x,label=names[p],color=colors[p],lw=2)
for a in axs:a.axhline(0,color='#555',ls='--');a.set_ylabel('Modeled seconds saved versus no cache');a.grid(alpha=.18);a.legend(fontsize=9)
axs[0].set(title='Vary container teardown cost',xlabel='Assumed seconds per container removal')
axs[1].set(title='Vary snapshot-image deletion cost',xlabel='Assumed seconds per image deletion')
fig.text(.08,.04,'Deletion costs are NOT measured. Each panel varies one unknown while holding the other at zero; zero is a scenario, not evidence.\nCount one removal per created resource, including final cleanup. Fresh fixture setup, lookup and inference remain excluded.\nThis tests sensitivity of additive work, not real elapsed RL time. The original four-policy replay outputs are unchanged.',fontsize=10,color='#475569')
for ext in ('png','pdf','svg'):fig.savefig(D/f'lifecycle-sensitivity.{ext}',dpi=170,bbox_inches='tight')
print(json.dumps(audit,indent=2))
