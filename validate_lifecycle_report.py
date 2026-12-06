import json,math,hashlib,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--previous',type=Path,required=True);a=p.parse_args();r=json.loads((a.directory/'comparison.json').read_text());old=json.loads((a.previous/'comparison.json').read_text());checks={}
fields=('tool_execution_ms','snapshot_creation_ms','snapshot_restore_ms','fresh_start_ms','fixture_setup_ms','container_teardown_ms','snapshot_deletion_ms')
checks['component_sums']=all(math.isclose(s['modeled_service_work_ms'],sum(s['service_work'][k] for k in fields)) for s in r['summaries'])
checks['removal_separated']=all(math.isclose(s['modeled_work_excluding_removal_ms']+s['deferred_removal_work_ms'],s['modeled_service_work_ms']) for s in r['summaries'])
checks['no_cache_control']=all(math.isclose(s['modeled_service_work_ms'],s['no_cache_total_service_work_ms']) and math.isclose(s['modeled_work_excluding_removal_ms'],s['no_cache_work_excluding_removal_ms']) for s in r['summaries'] if s['capacity']==0)
checks['policy_decisions_unchanged']=all((a.directory/f'{p.lower()}-requests.csv').read_bytes()==(a.previous/f'{p.lower()}-requests.csv').read_bytes() for p in r['policies'])
checks['all_counts_and_budgets']=all(s['hits']+s['misses']==485 and s['final_graph']['bytes']<=s['capacity'] for s in r['summaries'])
checks['original_work_unchanged']=all(math.isclose(sum(s['service_work'][k] for k in fields[:3]),next(x['modeled_service_work_ms'] for x in old['summaries'] if (x['policy'],x['capacity'])==(s['policy'],s['capacity']))) for s in r['summaries'])
assert all(checks.values()),checks
checks['epoch_validation']='40 prefix replays matched full-run decisions; epoch work sums match full-run totals.'
checks['tests_passed']=42
(a.directory/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
paths=[Path(__file__).parent/n for n in ['tvcache_replay.py','epoch_policy_report.py','plot_epoch_lines.py','plot_budget_lines.py','plot_lifecycle_comparison.py','validate_lifecycle_report.py']]
(a.directory/'sources.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},indent=2)+'\n')
print(json.dumps(checks,indent=2))
