"""Validated task-level CPU filesystem cost calibration; never invent missing tasks."""
import argparse,json,hashlib,statistics
from pathlib import Path
from collections import defaultdict


def build(directory):
    path=directory/'measurements.jsonl';events=[json.loads(l) for l in path.read_text().splitlines()]
    def key(e):return (e.get('task_id'),e.get('trajectory_id'),e.get('prefix_id'),e.get('repetition'))
    continuation={key(e):e.get('verified') for e in events if e['event']=='continuation_check'}
    samples=defaultdict(list)
    excluded=[]
    for e in events:
        if e['event']!='snapshot_probe':continue
        if not(e['app_files_equal'] and e['fork_isolated'] and continuation.get(key(e)) is True):
            excluded.append(dict(task_id=e['task_id'],prefix_id=e['prefix_id'],reason='restore/isolation/continuation not all verified'));continue
        samples[e['task_id']].append(e)
    tasks={}
    for task,rows in samples.items():
        fields={'create_ms':'snapshot_create_ms','restore_ms':'snapshot_restore_ms','storage_bytes':'snapshot_archive_allocated_bytes'}
        tasks[task]=dict(samples=len(rows),source_matching_samples=sum(r['source_prefix_matches'] for r in rows),
            distinct_prefixes=len({r['prefix_id'] for r in rows}),
            **{name:statistics.median(r[field] for r in rows) for name,field in fields.items()},
            ranges={name:[min(r[field] for r in rows),max(r[field] for r in rows)] for name,field in fields.items()})
    return dict(backend='podman_export_import',measurement_manifest=json.loads((directory/'manifest.json').read_text()),
        measurements_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),tasks=tasks,excluded=excluded,
        semantics='Per-task medians measured on validated CPU-replayed states; applying them to simulator states is an estimate. Allocated archive bytes proxy snapshot storage, not total image/layer storage. No process state; no full concurrency reproduction.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=build(a.directory);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['tasks'],indent=2))
