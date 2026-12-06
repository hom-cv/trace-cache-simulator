"""CPU trace replay: completion-time admission, LRU/LFU, no timing speedup claims."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import csv


@dataclass(frozen=True)
class Call:
    request_id: str
    task: str
    key: str
    start: int
    end: int
    size: int
    fingerprint: str
    successful: bool
    mutating: bool
    step: int | None = None
    phase: str = 'unknown'
    policy_version: int | None = None

    @property
    def cache_key(self):
        return (self.task, self.key)


def load_calls(source: Path, phase='all') -> list[Call]:
    """Read one raw run or its exported replay tree; reject duplicate requests."""
    if source.is_file():
        files = [source]
    else:
        exported = sorted(source.rglob('events.jsonl'))
        raw = sorted(source.rglob('events-*.jsonl'))
        if exported and raw:
            raise ValueError('Input mixes raw and exported events. Select exactly one run or replay directory.')
        files = exported or raw
    if not files:
        raise ValueError(f'No event files found in {source}')
    calls, seen = [], set()
    for file in files:
        with file.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if event.get('event') != 'tool_call':
                        continue
                    if phase != 'all' and event.get('phase') != phase:
                        continue
                    # run_id in replay exports is a group name, not a trajectory identity.
                    identity = (event['trajectory_id'], event['call_index'])
                    if identity in seen:
                        raise ValueError(f'Duplicate request {identity}; do not combine copies of a trace')
                    seen.add(identity)
                    result = event['result']
                    encoded = json.dumps(result, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
                    start, end = event['start_ns'], event['end_ns']
                    size = event.get('result_bytes', len(encoded))
                    if any(type(x) is not int for x in (start, end, size)) or start < 0 or end < start or size < 0:
                        raise ValueError('Expected nonnegative integer timestamps/size, with end >= start')
                    key = event['cache_key']
                    if not isinstance(key, str) or not key:
                        raise ValueError('A nonempty state-aware cache_key is required; commands alone are unsafe')
                    # Compute from the recorded payload rather than trusting a supplied hash.
                    fingerprint = hashlib.sha256(encoded).hexdigest()
                    calls.append(Call(f'{identity[0]}:{identity[1]}', str(event['task_id']), key,
                        start, end, size, fingerprint, result.get('exit_code') == 0,
                        event.get('state_mutating') is not False, event.get('training_step'),
                        event.get('phase', 'unknown'), event.get('policy_version')))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f'{file}:{line_number}: {error}') from error
    if not calls:
        raise ValueError('No tool calls match the selected phase')
    return sorted(calls, key=lambda c: (c.start, c.end, c.request_id))


@dataclass
class Entry:
    size: int
    frequency: int
    touched: int


class Cache:
    """Resident-only LFU counters; ties evict least recently used entries."""
    def __init__(self, policy: str, capacity: int, unit: str):
        if policy not in ('LRU', 'LFU') or unit not in ('entries', 'bytes') or capacity < 0:
            raise ValueError('Invalid cache configuration')
        self.policy, self.capacity, self.unit = policy, capacity, unit
        self.entries = {}
        self.used = self.peak = self.evictions = self.clock = 0

    def weight(self, size):
        return 1 if self.unit == 'entries' else size

    def fits(self, size):
        return self.capacity > 0 and self.weight(size) <= self.capacity

    def hit(self, key):
        if key not in self.entries:
            return False
        self.clock += 1
        e = self.entries[key]
        e.frequency += 1
        e.touched = self.clock
        return True

    def admit(self, key, size):
        # Concurrent duplicate executions do not count as cache accesses.
        if key in self.entries or not self.fits(size):
            return
        while self.used + self.weight(size) > self.capacity:
            if self.policy == 'LRU':
                victim = min(self.entries, key=lambda k: self.entries[k].touched)
            else:
                victim = min(self.entries, key=lambda k: (self.entries[k].frequency, self.entries[k].touched))
            self.used -= self.weight(self.entries.pop(victim).size)
            self.evictions += 1
        self.clock += 1
        self.entries[key] = Entry(size, 1, self.clock)
        self.used += self.weight(size)
        self.peak = max(self.peak, self.used)


def replay(calls: list[Call], policy='LRU', capacity=64, unit='entries', mode='stateful', include_errors=False):
    """Keep original request times fixed. Hits do not accelerate later actions."""
    if mode not in ('stateful', 'result-only'):
        raise ValueError('Unknown replay mode')
    calls = sorted(calls, key=lambda c: (c.start, c.end, c.request_id))
    variants = defaultdict(set)
    for c in calls:
        variants[c.cache_key].add(c.fingerprint)
    # Deliberately conservative offline screening, not an online prediction.
    conflicts = {key for key, values in variants.items() if len(values) > 1}
    cache = Cache(policy, capacity, unit)
    pending, inflight, seen, rows = [], Counter(), set(), []
    reasons = Counter()
    group_stats = {}
    hits = eligible = assumed_restores = 0

    def finish_until(timestamp):
        while pending and pending[0][0] <= timestamp:
            _, _, completed = heapq.heappop(pending)
            inflight[completed.cache_key] -= 1
            cache.admit(completed.cache_key, completed.size)

    for index, c in enumerate(calls):
        finish_until(c.start)
        key = c.cache_key
        if key in conflicts:
            reason = 'conflicting_results'
        elif not c.successful and not include_errors:
            reason = 'error_result'
        elif c.mutating and mode == 'result-only':
            reason = 'requires_state_restore'
        else:
            reason = None
            eligible += 1
        hit = False
        if reason is None:
            if cache.hit(key):
                hit = True
                hits += 1
                assumed_restores += int(c.mutating)
                reason = 'hit'
            else:
                if not cache.fits(c.size):
                    reason = 'disabled_or_oversize'
                elif inflight[key]:
                    reason = 'inflight'
                elif key in seen:
                    reason = 'evicted'
                else:
                    reason = 'cold'
                if cache.fits(c.size):
                    heapq.heappush(pending, (c.end, index, c))
                    inflight[key] += 1
                seen.add(key)
        reasons[reason] += 1
        group = (c.step, c.phase, c.policy_version)
        if group not in group_stats:
            group_stats[group] = dict(step=c.step, phase=c.phase, policy_version=c.policy_version, requests=0, hits=0)
        group_stats[group]['requests'] += 1
        group_stats[group]['hits'] += int(hit)
        rows.append(dict(request_index=index, request_id=c.request_id, task_id=c.task,
            start_ns=c.start, end_ns=c.end, training_step=c.step, phase=c.phase,
            policy_version=c.policy_version, cache_key=c.key, hit=hit, reason=reason,
            cumulative_hits=hits, resident_entries=len(cache.entries), resident_size=cache.used))
    if pending:
        finish_until(max(c.end for c in calls))
    groups = list(group_stats.values())
    for g in groups:
        g['misses'] = g['requests'] - g['hits']
        g['hit_rate'] = g['hits'] / g['requests']
    summary = dict(policy=policy, capacity=capacity, unit=unit, mode=mode,
        requests=len(calls), eligible_requests=eligible, hits=hits, misses=len(calls)-hits,
        bypasses=sum(reasons[r] for r in ('conflicting_results', 'error_result', 'requires_state_restore')),
        hit_rate=hits/len(calls) if calls else 0,
        eligible_hit_rate=hits/eligible if eligible else 0,
        assumed_environment_restores=assumed_restores, conflicting_keys=len(conflicts),
        evictions=cache.evictions, peak_resident_size=cache.peak, reasons=dict(reasons), groups=groups)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capacities', type=int, nargs='+', default=[0, 8, 16, 32, 64, 128, 256, 512])
    parser.add_argument('--unit', choices=['entries', 'bytes'], default='entries')
    parser.add_argument('--mode', choices=['stateful', 'result-only'], default='stateful')
    parser.add_argument('--phase', choices=['all', 'training', 'evaluation'], default='all')
    parser.add_argument('--include-errors', action='store_true')
    parser.add_argument('--detail-capacity', type=int, default=64)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if min(args.capacities) < 0 or args.detail_capacity < 0:
        parser.error('Capacities must be nonnegative')
    calls = load_calls(args.trace, args.phase)
    args.out.mkdir(parents=True, exist_ok=True)
    capacities = sorted(set(args.capacities + [args.detail_capacity]))
    summaries, details = [], {}
    for policy in ('LRU', 'LFU'):
        for capacity in capacities:
            summary, rows = replay(calls, policy, capacity, args.unit, args.mode, args.include_errors)
            summaries.append(summary)
            if capacity == args.detail_capacity:
                details[policy] = rows
                with (args.out/f'{policy.lower()}-requests.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader(); writer.writerows(rows)
    report = dict(trace=str(args.trace.resolve()), phase=args.phase, detail_capacity=args.detail_capacity,
        unit=args.unit, mode=args.mode, include_errors=args.include_errors,
        assumptions=[
            'Fixed recorded schedule; completed misses admit before starts at the same timestamp.',
            'Overlapping identical calls miss independently; no request coalescing.',
            'Stateful mode assumes correct environment restoration is available; costs and storage of snapshots are UNKNOWN.',
            'Byte budgets count result payload only, excluding keys, metadata and snapshots.',
            'Offline screening bypasses every key with conflicting recorded result payloads.',
            'A hit is a potential reuse under these assumptions, not evidence of safe state equivalence.',
            'All selected phases share a cold-start cache, retained across epochs/policy updates.',
            'LFU frequency starts at 1 on admission, increments only on hits, resets after eviction; LRU breaks ties.',
            'No latency savings, RL reward changes, or wall-clock speedups are inferred.'
        ], summaries=summaries)
    (args.out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    fields = ['policy','capacity','unit','requests','eligible_requests','hits','misses','bypasses','hit_rate',
              'eligible_hit_rate','assumed_environment_restores','evictions','peak_resident_size']
    with (args.out/'comparison.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader();writer.writerows(summaries)
    if args.plot:
        from plot import plot_report
        plot_report(report, details, args.out)
    for s in summaries:
        print(f"{s['policy']:3s} {s['capacity']:7d} {args.unit}: {s['hits']:4d} hits / {s['misses']:4d} misses ({s['hit_rate']:.2%})")


if __name__ == '__main__':
    main()
