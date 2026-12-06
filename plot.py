"""Render static, exportable cache-policy comparison figures from simulator output."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

COLORS = {'LRU': '#2474b5', 'LFU': '#d97620', 'COST':'#28844b', 'SIZE':'#9662b0', 'DENSITY':'#c43c39', 'PROBATION':'#178c8c', 'EXACT':'#956d3d', 'SKETCH':'#c02778'}


def plot_report(report, details, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    cap = report['detail_capacity']
    policies=list(dict.fromkeys(s['policy'] for s in report['summaries']))
    title = 'Potential tool-cache hits — LRU vs LFU'
    note = ('State restoration assumed; snapshot costs/storage unknown.' if report['mode']=='stateful'
            else 'Result-only mode: potentially mutating calls bypass the cache.')
    note += ' Fixed trace timing; misses include bypasses.'
    if report.get('backend') == 'upstream-tvcache-graph':
        title = 'TVCache graph replay — subtree eviction policies'
        note = 'Actual upstream graph; simulated sandboxes. Snapshot costs/storage unknown; fixed trace timing.'
        note += f" Eviction cadence: {report['interval_ms']} ms."
        if report.get('snapshot_calibration'):
            note='CPU-calibrated filesystem snapshots (task-median estimates); fixed trace timing.'
        title += ' (read-only classification)' if report.get('read_only_classification') else ''
    def capacity_axis(ax):
        values=sorted({s['capacity'] for s in report['summaries']})
        positive=[v for v in values if v>0]
        ax.set_xscale('symlog',base=2,linthresh=min(positive) if positive else 1)
        ax.set_xlim(0,max(values) or 1)
        def label(v):
            if report['unit']=='bytes':
                for scale,suffix in [(2**30,'GiB'),(2**20,'MiB'),(2**10,'KiB')]:
                    if v>=scale:return f'{v/scale:g} {suffix}'
            return str(v)
        ax.set_xticks(values,[label(v) for v in values],rotation=25 if report['unit']=='bytes' else 0,fontsize=8)
    if 'SKETCH' in policies:
        note += ' SKETCH: 2 KiB counters charged to byte budgets; extra to entry limits.'
    chosen = [s for s in report['summaries'] if s['capacity']==cap]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout='constrained')
    axes = axes.flatten()
    for policy in policies:
        rows = [s for s in report['summaries'] if s['policy']==policy]
        axes[0].plot([s['capacity'] for s in rows], [s['hit_rate'] for s in rows],
                     marker='o' if policy=='LRU' else 's', linestyle='-' if policy=='LRU' else '--',
                     color=COLORS[policy], label=policy, alpha=.85)
    axes[0].set(title='Hit rate by capacity', xlabel=f"Capacity ({report['unit']})", ylabel='Potential hit rate')
    capacity_axis(axes[0])
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylim(bottom=0);axes[0].legend();axes[0].grid(alpha=.2)
    for i, s in enumerate(chosen):
        axes[1].bar(i, s['hits'], color=COLORS[s['policy']], label='Hits' if i==0 else None)
        axes[1].bar(i, s['misses'], bottom=s['hits'], color='#dce1e7', label='Misses' if i==0 else None)
        axes[1].text(i, s['requests']*1.02, f"{s['hits']} hits\n{s['misses']} misses", ha='center', va='bottom')
    axes[1].set_xticks(range(len(chosen)), [s['policy'] for s in chosen])
    axes[1].set(title=f"Hits / misses at {cap} {report['unit']}", ylabel='Tool calls')
    axes[1].set_ylim(0, chosen[0]['requests']*1.22);axes[1].legend(loc='lower right')
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    groups=chosen[0]['groups'];positions=list(range(len(groups)))
    width=.8/len(chosen)
    for i,s in enumerate(chosen):
        offset=(i-(len(chosen)-1)/2)*width
        axes[2].bar([p+offset for p in positions], [g['hits'] for g in s['groups']], width=width,
                    color=COLORS[s['policy']], label=s['policy'])
    labels=[f"Step {g['step']}\n{g['phase']}\nv{g['policy_version']}" for g in groups]
    axes[2].set_xticks(positions, labels, fontsize=8)
    axes[2].set(title='Hits across training / evaluation', ylabel='Potential hits')
    axes[2].yaxis.set_major_locator(MaxNLocator(integer=True));axes[2].legend();axes[2].grid(axis='y',alpha=.2)
    for policy in policies:
        rows=[s for s in report['summaries'] if s['policy']==policy]
        axes[3].plot([s['capacity'] for s in rows], [s['evictions'] for s in rows],
                     marker='o' if policy=='LRU' else 's', linestyle='-' if policy=='LRU' else '--',
                     color=COLORS[policy], label=policy)
    axes[3].set(title='Evictions by capacity', xlabel=f"Capacity ({report['unit']})", ylabel='Evicted entries')
    capacity_axis(axes[3])
    axes[3].yaxis.set_major_locator(MaxNLocator(integer=True));axes[3].legend();axes[3].grid(alpha=.2)
    fig.suptitle(f"{title}\n{report['phase']} phases · {chosen[0]['requests']} calls\n{note.replace(' SKETCH:', chr(10)+'SKETCH:')}", fontsize=12)
    for ext in ('png','svg'):
        fig.savefig(output/f'comparison.{ext}', dpi=180)
    plt.close(fig)
    fig, ax=plt.subplots(figsize=(11,4),layout='constrained')
    for policy in policies:
        rows=details[policy]
        ax.step([int(r['request_index'])+1 for r in rows], [int(r['cumulative_hits']) for r in rows],
                where='post',color=COLORS[policy],linestyle='-' if policy=='LRU' else '--',label=policy)
    ax.set(title=f"Cumulative potential hits · {cap} {report['unit']} · {report['phase']} phases",
           xlabel='Request number (recorded start-time order)',ylabel='Cumulative hits')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2);ax.legend()
    fig.text(.5,.01,note,ha='center',fontsize=8)
    for ext in ('png','svg'):
        fig.savefig(output/f'cumulative-hits.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

    if report.get('snapshot_calibration'):
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
        for policy in policies:
            series=[s for s in report['summaries'] if s['policy']==policy]
            axes[0].plot([s['capacity'] for s in series],[s['modeled_service_work_saved_ms']/1000 for s in series],marker='o',color=COLORS[policy],label=policy)
        axes[0].axhline(0,color='black',linewidth=.8)
        capacity_axis(axes[0])
        axes[0].set(xlabel=f"High watermark ({report['unit']})",ylabel='Estimated service work saved (seconds)',title='Tool work avoided minus replay/snapshot work')
        axes[0].legend();axes[0].grid(alpha=.2)
        bottom=[0.0]*len(chosen)
        for field,label,color in [('tool_execution_ms','Tool executions','#7299bd'),('snapshot_creation_ms','Snapshot creation','#dc9a5e'),('snapshot_restore_ms','Snapshot restore','#75ad83')]:
            values=[s['service_work'][field]/1000 for s in chosen]
            axes[1].bar(range(len(chosen)),values,bottom=bottom,label=label,color=color)
            bottom=[b+v for b,v in zip(bottom,values)]
        axes[1].axhline(chosen[0]['no_cache_tool_work_ms']/1000,color='black',linestyle='--',label='Recorded no-cache tool work')
        axes[1].set_xticks(range(len(chosen)),[s['policy'] for s in chosen])
        axes[1].set(title=f"Service work at {cap} {report['unit']}",ylabel='Estimated additive service work (seconds)')
        axes[1].legend(fontsize=8)
        fig.suptitle('CPU-calibrated cost comparison — not wall-clock RL speedup\nIncludes tool, creation and restore work; excludes lookup, deletion and orchestration',fontsize=11)
        for ext in ('png','svg'):fig.savefig(output/f'cost-comparison.{ext}',dpi=180)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('results',type=Path)
    args=parser.parse_args();report=json.loads((args.results/'comparison.json').read_text())
    details={p:list(csv.DictReader((args.results/f'{p.lower()}-requests.csv').open())) for p in dict.fromkeys(s['policy'] for s in report['summaries'])}
    plot_report(report,details,args.results)
