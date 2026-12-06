# TVCache replay with LRU/LFU baselines

## Live three-epoch trace (62760237)

Use `--live-measurements` for live-cache traces. It reads `replay/requests.jsonl`
for actual execution-cost provenance; recorded cache-request latency must not be
used as the uncached command cost. The CLI rejects live input without this option.

This mode compares **eviction under fixed observed snapshot eligibility**, not
alternative admission policies: only the four measured snapshot prefixes are
eligible, no earlier than their recorded admission. Re-creation after eviction
is charged at the measured prefix creation cost. Restore cost uses that snapshot's
measured median, or an explicitly labeled task median for a never-restored snapshot.
The other modes' adaptive/calibrated admission rules below do not apply here.

```sh
trace-cache-simulator/.venv/bin/python trace-cache-simulator/tvcache_replay.py \
  terminal-bench-traces/runs/tb1-full-rl-62760237 --live-measurements \
  --policies LRU LFU COST SIZE --unit bytes --interval-ms 0 \
  --capacities 0 16384 134217728 268435456 536870912 805306368 1073741824 1610612736 2147483648 \
  --detail-capacity 1073741824 \
  --out trace-cache-simulator/results/live-3epoch-four-policy --plot
```

The budget charges upstream graph bytes plus allocated snapshot-archive bytes:
it is a **retained-storage proxy**, not RAM or imported-image physical storage.
Immediate eviction is selected explicitly for this experiment; no read-only
reclassification is enabled. Training and evaluation calls share the cache.
Verifier calls themselves are excluded from replay, along with inference, fresh
container setup, lookup and deletion costs. Compare additive modeled work, not
elapsed training speedup. All policies use the same recorded schedule and costs.

At 1 GiB, LRU / LFU / COST / SIZE obtain 33 / 36 / 39 / 33 hits out of 122.
Modeled tool+create+restore work is 276.0 / 237.8 / 237.8 / 276.0 seconds.
COST's three extra hits over LFU are later re-executed as ancestors, so total work
ties despite the hit difference. SIZE is largest-subtree-first. COST ranks
`sum((1 + past exact hits) * last observed runtime) / charged subtree bytes`.
At 0.75 GiB LRU uses less modeled work than COST/LFU despite fewer hits than COST;
at >=1.5 GiB all four tie. No policy dominates every budget/metric.

The 2-GiB control matches observed live counts (39 hits, four creations, 20
restores). The disabled-cache baseline is 394.1 seconds of estimated tool work.
Small budgets repeatedly create and discard snapshots, exceeding that baseline;
do not hide this admission/eviction interaction. `validation.json` records audits,
and `policy-comparison.png/.pdf/.svg` plots all tested budgets. 39 Python tests pass,
including measured-cost, snapshot-eligibility and no-cache accounting regressions.

This is the recommended backend. `simulator.py` remains the earlier flat-entry
baseline; **`tvcache_replay.py` uses actual upstream TVCache Rust graph code**.
It runs locally on CPU, without containers, model calls or GPU allocations.

## Source

Fresh clone: `vendor/tvcache-rust`, from
https://github.com/abhivijay96/tvcache-rust

Pinned commit: `a5842617105d9061ff5c070c26ceedffb4a8bb26`.
`vendor-source.json` records this pin. The runner refuses a changed commit or dirty
clone. The existing sibling `tvcache-rust` checkout is not used or modified.

The small Rust adapter in `tvcache-engine/` compiles upstream `ToolCallGraph`,
`Node`, reference counting, reclamation and fork-cost EMA directly from the clone.
LRU/LFU ranking is implemented in the adapter; no upstream files are patched.
It is a graph replay backend, not a running TCP server or real sandbox service.

## Run

From the project directory:

```sh
uv run --project trace-cache-simulator python trace-cache-simulator/tvcache_replay.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay \
  --out trace-cache-simulator/results/tvcache-rl90 \
  --capacities 0 8 16 32 64 128 256 512 --detail-capacity 32 --plot
```

Cargo builds the Rust adapter automatically. For graph-byte watermarks:

```sh
uv run --project trace-cache-simulator python trace-cache-simulator/tvcache_replay.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay \
  --out trace-cache-simulator/results/tvcache-rl90-bytes --unit bytes \
  --capacities 0 4096 16384 65536 262144 --detail-capacity 16384 --plot
```

The fresh clone is excluded from version control. To reproduce in another copy:

```sh
git clone https://github.com/abhivijay96/tvcache-rust.git trace-cache-simulator/vendor/tvcache-rust
git -C trace-cache-simulator/vendor/tvcache-rust checkout a5842617105d9061ff5c070c26ceedffb4a8bb26
```

## Common TVCache behavior under both policies

- Reconstruct canonical tool/argument paths from each complete terminal trajectory.
  Each task/root identity has its own graph; epochs share that graph. By default calls
  keep the mutation labels in the traces; the opt-in read-only experiment below
  excludes classified reads from the mutation chain.
- Use upstream `find`: exact result lookup plus deepest ancestor snapshot.
- A result hit returns without advancing the rollout's live environment.
- A miss chooses the deeper valid live environment or snapshot, or starts fresh.
  It replays missing stateful ancestors before the current command.
- Use upstream `insert`, including its requirement that parent nodes exist.
  Eviction can therefore cause later insertions to fail while a live environment
  continues deeper. These failures are counted, not hidden by invented parents.
- Model snapshot admission after accumulated executed time exceeds twice estimated
  fork cost. The initial estimate is 1000 ms, matching the inspected TVClient
  policy. `--fork-ms` supplies an explicit hypothetical constant fork cost;
  upstream EMA updates after modeled forks. Without it, costs remain unknown.
- Subtree removal marks snapshots reclaimable. Referenced snapshots are only
  drained after their leases are released, using upstream reference code.
- Returned nonzero-exit results are cacheable, matching TVClient's returned-value
  behavior. Wrapper failures and conflicting results bypass insertion as explicit
  conservative trace-adapter safeguards; conflict detection uses the whole input.

## Eviction baselines

Both choose among the same **non-root subtrees**, and removal deletes all descendant
nodes and marks their snapshots reclaimable:

- **LRU:** remove the subtree with the oldest most-recent node admission/access.
- **LFU:** remove the subtree with the smallest sum of exact-result and
  longest-prefix hit counters. Break ties using LRU, then stable task/path order.
  Counters start at zero on node creation and disappear with removed nodes.

These are graph-aware subtree baselines, not the earlier flat-entry LRU/LFU.
The common eviction cadence is 5 seconds, as in upstream. Watermarks can be
exceeded between ticks; `peak_resident_size` reports this. The pinned upstream
policy enforces the high watermark and does not use its configured low watermark;
this adapter also targets the high watermark. `--interval-ms 0` selects immediate
enforcement. Capacity zero is a special disabled-cache control with immediate
removal. No TTL is supplied because the traces do not specify one.

## What remains simulated

Snapshot IDs are logical handles, not actual container clones. Physical snapshot
storage and operation costs default to **null**, never zero. Graph-byte budgets
use upstream `Node` accounting (path, value, snapshot ID and scalar fields), which
excludes physical sandbox storage and allocator/container overhead.

The replay preserves recorded request arrivals. On a miss, suffix execution and
insertions are grouped at that request's recorded completion. Restored-snapshot
leases are conservatively held through that completion. It does not reschedule
requests for hypothetical hit savings or replay/restore overhead. Recorded suffix
outputs are reused as counterfactual outcomes; nondeterministic reexecution is
not established. Consequently, do not infer latency speedups or RL reward changes.

Exact result hits, snapshot restores, fresh/live environment use, suffix replay,
created/orphaned snapshots, missing-parent insert failures, and subtree/node
removal counts are reported separately in `comparison.json`. Per-request CSVs
include restore decisions and resume depth. CSV/PNG/SVG outputs compare hit/miss
counts, capacity sweeps, evictions, per-step hits and cumulative hits.

## Verification

```sh
cargo test --locked --manifest-path trace-cache-simulator/tvcache-engine/Cargo.toml
cargo build --locked --manifest-path trace-cache-simulator/tvcache-engine/Cargo.toml
python3 -m unittest discover -s trace-cache-simulator/tests -v
```

Four Rust tests verify real upstream parent requirements, ancestor lookup,
reference-safe deferred reclamation, subtree removal and LRU/LFU differences.
Six Python integration tests cover lazy live state, suffix replay, snapshot resume,
concurrent misses, disabled caching, conflict exclusion and explicit cost scenarios.
The earlier flat baseline has 19 additional tests.

## Read-only command experiment

Enable `--read-only` to treat simple `ls`, `pwd`, and `cat` commands as stateless:

```sh
uv run --project trace-cache-simulator python trace-cache-simulator/tvcache_replay.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay \
  --out trace-cache-simulator/results/read-only-enabled --read-only --plot
```

This is an opt-in replay heuristic. Pipelines, redirections, substitutions,
multiline scripts, shell composition, unknown executables/options and stdin-only
`cat` remain stateful. Classification never executes the command. It assumes
normal trusted utilities and ignores filesystem access-time changes; it is not
proof of absence of side effects (special files, shell customization, etc.).
`classification.json` records every decision. The input traces are unchanged.

A stateless call is still looked up **under its preceding mutation history**.
It becomes a leaf, does not extend subsequent keys/live state, is not replayed
when recovering state, and cannot create a post-command snapshot. Its execution
time still contributes to replay-cost debt, matching TVClient. Conflicting result
payloads under a rekeyed path bypass insertion as before.

Controlled rerun on the same 396 calls, five-second cadence, all phases:
50 calls reclassified (43 `ls`, 7 `cat`; no eligible `pwd`). No conflicting
result keys were introduced. At 32 nodes, LRU rises from 5 to 35 hits and LFU
stays at 18. At 512 nodes both rise from 18 to 46 hits (4.55% to 11.62%).
The new classification changes graph topology; small-cache policy rankings can
therefore change, not just the number of available reuse opportunities.

Combined comparison: `results/read-only-comparison/before-after.png` (also SVG,
CSV, JSON). Reproduce that plot with `compare_read_only.py`, passing the baseline
and enabled result directories plus `--out`. It verifies matching experimental
settings before comparing. Tests additionally cover shell classification, path
reconstruction, mutation-dependent reads, no read snapshots, and suffix replay.

## CPU-calibrated four-policy comparison

`--policies LRU LFU COST SIZE` now compares four strategies on the same graph,
admission rules, reference protection and eviction cadence. It is the default
policy list; pass `--policies LRU LFU` to reproduce a two-policy comparison.

- **COST** evicts the smallest `sum((1 + past exact hits) * last observed tool
  runtime_ms) / charged_subtree_bytes`. The added 1 is a cold-entry prior, not a
  reuse probability. No future request count or future execution timing is used
  in eviction scores. Snapshot value through LPM is not separately predicted.
- **SIZE** evicts the largest charged subtree first (largest-first baseline).
- Both break score ties using LRU and stable task/path order.

Supply `--snapshot-costs <calibration.json>` built by `calibration.py` from CPU
measurements. Only samples passing restored file equality, isolation and a next-
command continuation check enter task medians. Replay/source-output equality is
reported separately. All uses of these task medians in the simulator are labeled
estimates, even if a historical prefix was sampled. Missing task coverage is an
error; costs are not silently replaced with zero or another task's value.

With calibration, snapshot admission compares accumulated executed tool time to
measured median creation + restoration cost (same rule for all four policies).
This calibrated break-even threshold replaces the uncalibrated two-times-fork-EMA
rule because export/import creation and clone startup have different costs.

Snapshot estimates are charged when creation/restore occurs, including discarded
orphan creations. Byte budgets and COST/SIZE denominators include graph bytes
plus the allocated-archive-byte storage proxy of resident or referenced pending-
deletion snapshots. Reclamation releases that charge only when the lease allows
it. Archive bytes are measured, but they are **not a measurement of imported
image physical storage or RAM**; sharing/allocator/service overhead is unknown.

Cost plots report additive service work: sum of recorded tool runtimes for modeled
executions (including suffix replay), plus estimated creation and restore work.
Compare against summed recorded no-cache tool runtimes. Lookup, deletion, initial
sandbox startup, model inference and orchestration are excluded from both sides
or unmodeled, so the difference is **not an end-to-end speedup**. Arrivals remain
fixed. A zero-capacity control performs no cache insertion or snapshot creation.

Example (from the project root):

```sh
python3 trace-cache-simulator/calibration.py \
  terminal-bench-traces/runs/fs-calibration-dec06/measurements \
  --out trace-cache-simulator/calibrations/fs-dec06.json
uv run --project trace-cache-simulator python trace-cache-simulator/tvcache_replay.py \
  terminal-bench-traces/runs/tb1-full-rl-62719133-replay --read-only \
  --snapshot-costs trace-cache-simulator/calibrations/fs-dec06.json \
  --out trace-cache-simulator/results/four-policy-calibrated --plot
```

`cost-comparison.png/.svg` adds service-work savings and a tool/snapshot breakdown
to the existing hit/miss, eviction, epoch and cumulative-hit plots.


The Dec 6 measured run is recorded in `../dec 6 process.md`. For the storage-budget
sweep, append these options to the replay command above (changing its output):

```sh
--unit bytes --capacities 0 16384 65536 262144 1048576 67108864 536870912 2147483648 \
--detail-capacity 65536 --out trace-cache-simulator/results/four-policy-calibrated-bytes
```

The entry and byte sweeps are separate experiments. The latter charges disk archive
allocation as a retained-storage proxy alongside graph bytes; it is not a RAM limit.
Periodic eviction can overshoot the watermark between ticks. On this trace, five
modeled creations and zero restores mean snapshot creation costs outweigh result-hit
savings at every nonzero tested budget. Historical uncalibrated results above are
retained for provenance; use the calibrated result directories for current comparisons.


## Additional policy search (Dec 6)

Implemented three resident-history variants first: `DENSITY` (subtree exact/LPM
hits per node or charged byte), `PROBATION` (evict subtrees with no exact hits
first, LRU ties), and `EXACT` (subtree exact hits only, LRU ties). They tied LFU's
hit counts at every tested budget. Full results, including non-winning variants,
are in `results/policy-search-entries/` and `results/policy-search-bytes/`.

`SKETCH` is a custom sketch-frequency eviction baseline, **not a complete TinyLFU
implementation**. It records every lookup, including misses, in four rows of 256
saturating uint16 counters with fixed seeded FNV hashes. A candidate subtree is
ranked by its root key's minimum counter estimate; lowest frequency is evicted,
with LRU and stable task/path ties. The key includes task/root namespace and full
state-dependent command path. History survives eviction, and counters halve every
1,024 requests (this 396-call trace does not exercise aging). There is no admission
filter or task-specific scoring, and no future requests enter the score. Snapshot
admission and reference protection are unchanged. Collisions may overestimate
frequency; subtree-root scoring does not sum descendant benefit.

Its 2,048-byte counter array is charged to byte budgets; entry budgets exclude
metadata. Shared graph/recency-map allocator overhead remains unmeasured, as in
the other policies. Byte budgets below 2 KiB are rejected for this policy; zero
capacity remains a no-cache control with no sketch. This is not a total process
memory measurement. The policy parameters were fixed before its first trace run.

At 16 entries: SKETCH 37 hits, LFU 27, LRU 18. At 16 KiB (including sketch counters):
SKETCH 37, LFU 27, LRU 24. Larger tested budgets tie LFU. All ten additional hits
versus LFU are `ls -la /app/recovered/` during training step 3 of
recover-obfuscated-files; there are no lost hits at these two budgets. This is
exploratory selection on the existing trace, not held-out validation or evidence
of general superiority. Snapshot overhead still exceeds total tool savings.

Reproduce using the calibrated command above plus:

```sh
--policies LRU LFU SKETCH --detail-capacity 16 \
--out trace-cache-simulator/results/sketch-entries
```

For byte budgets, use the existing byte sweep with `--policies LRU LFU SKETCH`,
`--detail-capacity 16384` and `--out trace-cache-simulator/results/sketch-bytes`.
Both result folders include hit/miss, cumulative-hit and service-work PNG/SVG
plots, all budget results in JSON/CSV, and request-level details at the highlighted
budget. Run with `--plot`. The original LRU/LFU measurements remain unchanged.


## Measured container lifecycle costs

`--lifecycle-costs <calibration.json>` with `--live-measurements` adds measured
CPU task medians for fresh startup, fixture setup, fresh/restored container
teardown, and snapshot-image deletion. Restore startup already belongs to restore
cost and is never charged as a fresh start. Each created container/image incurs
one eventual removal charge, including orphans and end-of-run cleanup. Removal
is allocated to its creation epoch for accounting, not modeled as a scheduled
blocking operation. Admission/eviction scores and cache decisions are unchanged.

Two totals are reported: `modeled_service_work_ms` includes all measured lifecycle
components; `modeled_work_excluding_removal_ms` excludes deferred cleanup, per the
user-selected primary comparison. Matching no-cache baselines include one fresh
start/fixture setup per trajectory, plus teardown only in the full-lifecycle view.
Neither total is wall time. Deferring physical snapshot deletion may temporarily
exceed the retained-storage proxy budget; no cleanup scheduler is simulated.

## Dec 6 — TCG-aware eviction pilot (CPU only)

Implemented `TCG` in the replay engine using the pinned TVCache graph. No GPUs or new rollouts.

For each candidate subtree, sum two kinds of retained utility, then divide by charged subtree bytes:
- Result utility: `(1 + past exact hits) × tool execution cost` per node.
- Snapshot utility: `(1 + past longest-prefix matches) × max(root-to-snapshot execution cost − restore cost, 0)` per snapshot.

Evict the lowest score first; break ties by LRU, then deterministic task/path order. Ancestor execution cost comes from resident graph runtimes. Restore estimates use the same offline measured/calibrated costs as evaluation. Unknown restore costs get no snapshot bonus. Eight logical bytes per restore estimate are charged until its snapshot is reclaimed; allocator/map overhead is not measured. Admission and reference-count protection remain unchanged.

This is an additive heuristic, not exact predicted savings: nested snapshots can overlap in value, LPM lookups need not cause actual restores, and another retained ancestor can make full-prefix reconstruction unnecessary. No future request frequencies or task-specific tuning are used. The existing offline conflicting-output filter still uses the full trace.

