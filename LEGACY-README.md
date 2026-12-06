# Tool-call cache replay: LRU and LFU

**Use [TVCACHE.md](TVCACHE.md) for the new upstream-TVCache backend**: it compiles
a fresh pinned clone and adds LRU/LFU subtree eviction. The documentation below
describes the earlier flat-entry baseline (`simulator.py`), kept for comparison.

A standalone CPU simulator for the existing terminal traces. It does not modify
`tvcache-rust`, run the model, or use GPUs. It compares cache hits, misses and
**evictions** under capacity limits; it does not simulate training or speedups.

## Run

From the project directory containing this folder:

```sh
uv sync --project trace-cache-simulator
uv run --project trace-cache-simulator python trace-cache-simulator/simulator.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay \
  --out trace-cache-simulator/results/rl90-entries \
  --capacities 0 8 16 32 64 128 256 512 --detail-capacity 8 --plot
```

For a result-payload byte budget:

```sh
uv run --project trace-cache-simulator python trace-cache-simulator/simulator.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay \
  --out trace-cache-simulator/results/rl90-bytes --unit bytes \
  --capacities 0 1024 4096 16384 65536 262144 --detail-capacity 16384 --plot
```

Use `--phase training` to exclude evaluation calls. Otherwise all recorded phases
share the cache. Use `--mode result-only` to exclude calls that may mutate state.
The replay core requires only Python's standard library; omit `--plot` and use
`python3` if Matplotlib is unavailable. `uv.lock` pins plotting dependencies.

## What the simulator does

1. Load one raw run (`events-*.jsonl`) or replay tree (`*/events.jsonl`). Reject
   duplicate requests and mixed raw/export copies. Sort calls by start timestamp.
2. Start each policy/capacity experiment with an empty cache. Keys use
   `(task_id, cache_key)`: the trace's full state/command prefix, not command text.
3. Look up at request start. A miss becomes available only at its recorded finish.
   Process finishes before starts at equal timestamps. Overlapping identical
   misses execute independently; there is no request coalescing.
4. Admit eligible completed misses. If space is needed, evict entries until the
   new result fits. Byte budgets may require multiple evictions. Oversized entries
   bypass admission without evicting anything. Capacity zero disables caching.
5. Keep cache contents across tasks, epochs and policy updates. A model update
   alone does not invalidate an otherwise valid tool result.

**LRU:** evict the entry least recently hit or admitted. Hits refresh recency.

**LFU:** evict the resident entry with the lowest frequency; use LRU for ties.
Frequency starts at 1 on admission and increments on hits. It resets after
eviction; there is no global history or frequency aging. Duplicate in-flight
completions do not increase frequency or refresh recency if the key is resident.

Admission is the same for both: successful results by default (`exit_code == 0`).
`--include-errors` permits nonzero exits. Keys with differing recorded result
payloads are bypassed for the whole replay. This is conservative **offline
screening using the selected trace**, not an online conflict detector. Payload
hashes are computed from the actual results. Result sizes use recorded
`result_bytes`, with canonical JSON bytes as a fallback.

## Interpreting these terminal traces

The traces conservatively label all tool calls as potentially mutating. Default
`stateful` mode therefore reports **potential hits assuming that the correct
post-call environment can be restored**. It does not implement snapshots,
measure restores, or establish that a repeated prefix is safe to reuse.

In `result-only` mode only explicitly non-mutating calls are eligible; this
particular dataset consequently has zero hits. Unknown mutation status also
bypasses admission. Neither mode claims measured cache hits.

Byte limits count **result payloads only**. Keys, metadata and especially sandbox
snapshot storage are not included. A byte-budget result is not a bound on total
stateful-cache memory. Snapshot creation, clone/restore latency and storage are
unknown, not zero. No execution-time savings are calculated.

Recorded arrivals remain fixed: a hypothetical hit does not move subsequent
commands earlier. This isolates replacement-policy behavior under the observed
schedule. It cannot predict changes to concurrency, model actions or RL rewards.

## Output

- `comparison.png` / `.svg`: hit rates by capacity, hits/misses, per-step hits,
  and eviction counts.
- `cumulative-hits.png` / `.svg`: accumulated hits in request-start order.
- `comparison.json`: all settings, assumptions, miss reasons and per-phase groups.
- `comparison.csv`: compact per-policy/capacity totals.
- `lru-requests.csv`, `lfu-requests.csv`: each request's decision, miss reason and
  resident size at lookup for the selected `--detail-capacity`.

Misses include bypasses; `bypasses` is also reported separately. `eligible_requests`
excludes failed/conflicting/forbidden-mutating results, but includes oversized
results, since those are capacity misses. Reasons distinguish cold, evicted,
in-flight, disabled/oversized, error, conflicting-result and restore-required
cases. Evictions count removals on admission, including final pending completions.

Replot existing output without rerunning the simulator:

```sh
uv run --project trace-cache-simulator python trace-cache-simulator/plot.py \
  trace-cache-simulator/results/rl90-entries
```

## Initial results: the 90-rollout, three-epoch run

396 calls; all training/evaluation phases included; stateful assumptions above.
With 8 entries, LRU gives 5 hits / 391 misses (1.26%), while LFU gives
18 hits / 378 misses (4.55%). With 64 or more entries, both get 18 hits.
This trace has little exact-prefix repetition. These numbers support a comparison
on this workload, not a general claim that LFU is better.

## Tests

```sh
python3 -m unittest discover -s trace-cache-simulator/tests -v
```

Tests cover eviction differences, LFU ties/reset, multi-entry byte eviction,
oversized/disabled caches, completion ordering, concurrent misses, conflicting
results, mutation modes, cross-policy reuse, input validation and accounting.

## Relationship to TVCache

This is an independent **flat-entry replacement-policy baseline**, not a faithful
reimplementation of TVCache. Inspection of the local `tvcache-rust` and `tvclient`
code shows these important differences:

| Behavior | This simulator | Local TVCache implementation |
| --- | --- | --- |
| Identity | Task + recorded state-prefix hash | Tool Call Graph paths; stateful calls extend the chain |
| Lookup | Exact key only | Exact value or deepest ancestor with a sandbox snapshot |
| Eviction | Individual result entries, immediate capacity enforcement | Graph/node and sandbox management, background TTL/watermark enforcement |
| Sandbox safety | Restoration assumed in stateful mode | Reference tracking protects snapshots in use |
| Snapshot admission | Not modeled | Accumulated replay cost compared with an estimated fork-cost threshold |
| Budget | Entry count or result bytes | Graph/cache accounting plus sandbox lifecycle |

The LRU/LFU rules are implemented correctly as standalone eviction policies, but
their results must not be labeled as LRU/LFU **inside TVCache**. A faithful policy
comparison needs a common graph/sandbox model, identical admission and accounting,
ancestor restoration and suffix replay, reference protection, and measured or
explicitly parameterized snapshot costs. Those are not silently treated as zero.
See `../tvcache-rust/README.md`, `../tvcache-rust/src/cache_policy_enforcer.rs`,
and `../tvclient/tvclient/snapshot_policy.py` for the inspected implementation.
