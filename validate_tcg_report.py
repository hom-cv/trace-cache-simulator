"""Check new policy accounting and unchanged baseline results."""
import argparse, hashlib, json, math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--previous',type=Path,required=True);a=p.parse_args()
r=json.loads((a.directory/'comparison.json').read_text());old=json.loads((a.previous/'comparison.json').read_text());epochs=json.loads((a.directory/'epoch-metrics.json').read_text())
components=['tool_execution_ms','snapshot_creation_ms','snapshot_restore_ms','fresh_start_ms','fixture_setup_ms','container_teardown_ms','snapshot_deletion_ms']
checks={
 'baseline_summaries_unchanged':all(s==next(x for x in r['summaries'] if (s['policy'],s['capacity'])==(x['policy'],x['capacity'])) for s in old['summaries']),
 'baseline_request_decisions_unchanged':all((a.directory/f'{pol.lower()}-requests.csv').read_bytes()==(a.previous/f'{pol.lower()}-requests.csv').read_bytes() for pol in old['policies']),
 'cost_component_sums':all(math.isclose(s['modeled_service_work_ms'],sum(s['service_work'][k] for k in components)) for s in r['summaries']),
 'removal_separated':all(math.isclose(s['modeled_work_excluding_removal_ms']+s['deferred_removal_work_ms'],s['modeled_service_work_ms']) for s in r['summaries']),
 'no_cache_control':all(math.isclose(s['modeled_service_work_ms'],s['no_cache_total_service_work_ms']) for s in r['summaries'] if s['capacity']==0),
 'counts_and_budgets':all(s['hits']+s['misses']==s['requests'] and s['final_graph']['bytes']<=s['capacity'] for s in r['summaries']),
 'epoch_totals':all(math.isclose(sum(x['modeled_service_work_ms'] for x in epochs['rows'] if x['policy']==s['policy']),s['modeled_service_work_ms']) for s in r['summaries'] if s['capacity']==r['detail_capacity']),
}
assert all(checks.values()),checks
checks['prefix_validation']=epochs['validation'];checks['prefix_replays']=len(epochs['rows'])
(a.directory/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
base=Path(__file__).resolve().parent
files=[base/n for n in ['tvcache-engine/src/main.rs','tvcache_replay.py','epoch_policy_report.py','plot_epoch_lines.py','plot_budget_lines.py','plot_lifecycle_comparison.py','validate_tcg_report.py']]
files+=list(a.directory.glob('*.json'))+list(Path(r['trace']).rglob('events*.jsonl'))
(a.directory/'sources.json').write_text(json.dumps({str(f.resolve()):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.name!='sources.json'},indent=2)+'\n')
print(json.dumps(checks,indent=2))
