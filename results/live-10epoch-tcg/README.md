# TCG-aware policy comparison


Implemented `TCG` in the replay engine using the pinned TVCache graph. No GPUs or new rollouts.

For each candidate subtree, sum two kinds of retained utility, then divide by charged subtree bytes:
- Result utility: `(1 + past exact hits) × tool execution cost` per node.
- Snapshot utility: `(1 + past longest-prefix matches) × max(root-to-snapshot execution cost − restore cost, 0)` per snapshot.

Evict the lowest score first; break ties by LRU, then deterministic task/path order. Ancestor execution cost comes from resident graph runtimes. Restore estimates use the same offline measured/calibrated costs as evaluation. Unknown restore costs get no snapshot bonus. Eight logical bytes per restore estimate are charged until its snapshot is reclaimed; allocator/map overhead is not measured. Admission and reference-count protection remain unchanged.

This is an additive heuristic, not exact predicted savings: nested snapshots can overlap in value, LPM lookups need not cause actual restores, and another retained ancestor can make full-prefix reconstruction unnecessary. No future request frequencies or task-specific tuning are used. The existing offline conflicting-output filter still uses the full trace.

At 1 GiB (485 calls, 10 epochs):

| Policy | Hits | Work excluding deferred removal (s) | Full lifecycle work (s) |
|---|---:|---:|---:|
| LRU | 95 | 1320.15 | 2410.86 |
| LFU | 117 | 1064.81 | 2143.73 |
| Cost-aware | 136 | 1033.10 | 2080.14 |
| Size-aware | 79 | 1533.85 | 2635.93 |
| TCG-aware | 136 | 1033.10 | 2080.14 |

TCG matches COST on hits and work at every tested budget, including each epoch at 1 GiB. It changes some graph evictions at 1.5/2 GiB, without further work savings. At 1 GiB it saves 21.7% modeled work versus LRU and 3.0% versus LFU; this does not establish an advantage over COST. No elapsed RL speedup claim.

Results and PNG/PDF/SVG charts: `trace-cache-simulator/results/live-10epoch-tcg/`. Existing results and poster ZIP preserved. Validation: 42 Python tests, 12 Rust tests, 50 epoch-prefix comparisons, baseline decisions/totals unchanged, component sums and final budgets checked.

## Reproduce from the project root

```sh
trace-cache-simulator/.venv/bin/python trace-cache-simulator/tvcache_replay.py terminal-bench-traces/runs/tb1-full-rl-62763058 --live-measurements --lifecycle-costs terminal-bench-traces/runs/lifecycle-cpu-dec06/calibration.json --unit bytes --interval-ms 0 --policies LRU LFU COST SIZE TCG --capacities 0 16384 134217728 268435456 536870912 805306368 1073741824 1610612736 2147483648 8589934592 --detail-capacity 1073741824 --out trace-cache-simulator/results/live-10epoch-tcg
trace-cache-simulator/.venv/bin/python trace-cache-simulator/epoch_policy_report.py trace-cache-simulator/results/live-10epoch-tcg
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_epoch_lines.py trace-cache-simulator/results/live-10epoch-tcg
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_budget_lines.py trace-cache-simulator/results/live-10epoch-tcg
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_lifecycle_comparison.py trace-cache-simulator/results/live-10epoch-tcg
trace-cache-simulator/.venv/bin/python trace-cache-simulator/validate_tcg_report.py trace-cache-simulator/results/live-10epoch-tcg --previous trace-cache-simulator/results/live-10epoch-lifecycle
```

The source run contains 4 actual weight updates across 10 epochs, two controlled tasks with shared preparation prefixes, and 18 observed snapshot candidates. Cache remains warm across epochs. Primary work includes execution, snapshot creation/restoration, fresh startup and fixtures. Deferred teardown/image deletion is included in the full lifecycle comparison. Budget is graph plus archive storage and logical policy metadata, not physical RAM. All policies use identical offline cost profiles and eligibility. Plotted points are measured replay budgets, not interpolation measurements. TCG and COST curves overlap because their measured outcomes tie.
