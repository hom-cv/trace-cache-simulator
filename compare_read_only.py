"""Plot a controlled all-stateful versus read-only-classified TVCache experiment."""
import argparse,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def compare(before,after,out):
    b=json.loads((before/'comparison.json').read_text());a=json.loads((after/'comparison.json').read_text())
    for key in ('trace','upstream','phase','unit','interval_ms','fork_ms'):
        if a[key]!=b[key]:raise ValueError(f'Unmatched experiment setting: {key}')
    if b.get('read_only_classification') or not a.get('read_only_classification'):raise ValueError('Expected baseline then read-only experiment')
    old={(s['policy'],s['capacity']):s for s in b['summaries']}
    new={(s['policy'],s['capacity']):s for s in a['summaries']}
    if old.keys()!=new.keys():raise ValueError('Capacity sets differ')
    rows=[]
    for key,n in new.items():
        o=old[key];assert n['requests']==o['requests']
        rows.append(dict(policy=key[0],capacity=key[1],requests=n['requests'],
            baseline_hits=o['hits'],stateless_hits=n['hits'],extra_hits=n['hits']-o['hits'],
            baseline_hit_rate=o['hit_rate'],stateless_hit_rate=n['hit_rate'],
            baseline_misses=o['misses'],stateless_misses=n['misses']))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'before-after.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'before-after.json').write_text(json.dumps(dict(stateless_calls=a['stateless_calls'],rows=rows),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,policy in zip(axes,('LRU','LFU')):
        r=[r for r in rows if r['policy']==policy]
        ax.plot([x['capacity'] for x in r],[x['baseline_hit_rate'] for x in r],'o--',color='#687687',label='All calls stateful')
        ax.plot([x['capacity'] for x in r],[x['stateless_hit_rate'] for x in r],'o-',color='#168774',label='Simple ls / pwd / cat stateless')
        ax.set_xscale('symlog',base=2,linthresh=1)
        ax.set_xticks([x['capacity'] for x in r],[str(x['capacity']) for x in r],rotation=35)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,max(.01,max(x['stateless_hit_rate'] for x in rows)*1.15,max(x['baseline_hit_rate'] for x in rows)*1.15))
        ax.set(title=policy,xlabel='Graph high watermark (nodes)',ylabel='Simulated result-hit rate');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle(f"TVCache: effect of read-only classification\n{rows[0]['requests']} calls · {a['stateless_calls']} reclassified · same five-second eviction cadence\nRead-only results still depend on preceding mutations; fixed trace schedule",fontsize=12)
    for ext in ('png','svg'):fig.savefig(out/f'before-after.{ext}',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();compare(a.before,a.after,a.out)
