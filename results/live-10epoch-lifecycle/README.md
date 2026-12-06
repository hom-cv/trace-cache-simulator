# Ten-epoch replay with measured lifecycle costs

CPU calibration: job 62767343, 12 verified cycles (two states/task × three repeats),
zero GPUs. Raw measurements: terminal-bench-traces/runs/lifecycle-cpu-dec06/.
Task medians in lifecycle-calibration.json estimate startup, fixture setup,
container removal and snapshot-image deletion. Original live tool/snapshot/restore
costs are retained. Reconstructed-state CPU timings are not GPU-host ground truth.

Primary figures use modeled_work_excluding_removal_ms: tool execution, snapshot
create/restore, fresh startup and fixture setup. Container/image removals are
reported separately as deferred work, per user preference. modeled_service_work_ms
includes full lifecycle. No-cache references use the same accounting scope.

Removal is charged once per created resource, including orphan images and final
cleanup, at its creation epoch. This is work accounting, not a cleanup scheduler
or a measured training critical path. Snapshot reclamation may be required to
respect physical storage limits; the replay budget is graph + archive-byte proxy.
Two conflicting pip-output prefixes remain excluded. Live hit counts are not
reproduced; cache decisions match the previous conservative replay exactly.

## Reproduce from project root

```sh
trace-cache-simulator/.venv/bin/python trace-cache-simulator/tvcache_replay.py \
 terminal-bench-traces/runs/tb1-full-rl-62763058 --live-measurements \
 --lifecycle-costs terminal-bench-traces/runs/lifecycle-cpu-dec06/calibration.json \
 --unit bytes --interval-ms 0 --policies LRU LFU COST SIZE \
 --capacities 0 16384 134217728 268435456 536870912 805306368 1073741824 1610612736 2147483648 8589934592 \
 --detail-capacity 1073741824 --out trace-cache-simulator/results/live-10epoch-lifecycle
trace-cache-simulator/.venv/bin/python trace-cache-simulator/epoch_policy_report.py trace-cache-simulator/results/live-10epoch-lifecycle
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_epoch_lines.py trace-cache-simulator/results/live-10epoch-lifecycle
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_budget_lines.py trace-cache-simulator/results/live-10epoch-lifecycle
trace-cache-simulator/.venv/bin/python trace-cache-simulator/plot_lifecycle_comparison.py trace-cache-simulator/results/live-10epoch-lifecycle
```

All costs are additive estimates. Lookup, verifier execution, model inference,
snapshot archive unlink and instrumentation costs are excluded; fixture copying
is included. Process memory is not preserved by the filesystem snapshot backend.
