"""Read measured live trace costs for a fixed observed-snapshot eligibility experiment."""
import json,statistics
from collections import defaultdict

def attach(records,source):
    directory=source/'replay'
    requests={f"{r['trajectory_id']}:{r['prefix_depth']-1}":r for r in map(json.loads,(directory/'requests.jsonl').read_text().splitlines())}
    for row in records:
        r=requests[row['call'].request_id]
        if r['key']!=row['call'].key or r['execution_cost_ms'] is None:raise ValueError('Missing or mismatched measured execution cost')
        row['execution_cost_ms']=r['execution_cost_ms']
    restorations=list(map(json.loads,(directory/'restores.jsonl').read_text().splitlines()))
    by_snapshot=defaultdict(list);by_task=defaultdict(list)
    for r in restorations:
        if not r['verified']:raise ValueError('Unverified restore')
        by_snapshot[r['snapshot_id']].append(r['restore_ms']);by_task[r['task_id']].append(r['restore_ms'])
    snapshots={}
    for r in map(json.loads,(directory/'snapshots.jsonl').read_text().splitlines()):
        if not r['attached_prefix_key']:raise ValueError('Snapshot prefix unavailable')
        samples=by_snapshot[r['snapshot_id']] or by_task[r['task_id']]
        if not samples:raise ValueError('No measured restore cost for task')
        snapshots[r['attached_prefix_key']]=dict(create_ms=r['create_ms'],restore_ms=statistics.median(samples),
            storage_bytes=r['archive_allocated_bytes'],available_ns=r['available_ns'],
            restore_cost_source='same snapshot median' if by_snapshot[r['snapshot_id']] else 'task median estimate (snapshot never restored)',
            observed_snapshot_id=r['snapshot_id'])
    return dict(snapshots=snapshots,admission='Fixed observed snapshot prefixes, eligible no earlier than their recorded admission. No unmeasured snapshot candidates.',
                costs='Measured exact-prefix execution references; snapshot creation and allocated archive bytes measured; restoration uses snapshot median or explicit task-median fallback.')
