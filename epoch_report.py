"""Derive per-epoch work from replay prefixes, checking identical policy decisions."""

import json
import math
import csv
from pathlib import Path
from replay import CacheEngine, prepare_trace, run_replay
from trace_loader import attach_live_costs


def build_epoch_report(directory):
    report = json.loads((directory / "comparison.json").read_text())
    assert report["interval_ms"] == 0 and report["live_profile"]
    records = prepare_trace(
        Path(report["trace"]), report["phase"], report["read_only_classification"]
    )
    profile = attach_live_costs(records, Path(report["trace"]))
    epochs = sorted({r["call"].step for r in records})
    lifecycle = report.get("lifecycle_calibration")
    cap = report["detail_capacity"]
    engine = CacheEngine()
    rows = []
    try:
        for policy in report["policies"]:
            full, decisions = run_replay(
                engine,
                records,
                policy,
                cap,
                report["unit"],
                interval_ms=0,
                live_profile=profile,
                conflict_records=records,
                lifecycle_costs=lifecycle,
            )
            original = next(
                s
                for s in report["summaries"]
                if s["policy"] == policy and s["capacity"] == cap
            )
            assert full == original, "Replay differs from saved comparison"
            previous = None
            for epoch in epochs:
                prefix = [r for r in records if r["call"].step <= epoch]
                selected = [r for r in prefix if r["call"].step == epoch]
                assert not any(
                    r["call"].end > min(n["call"].start for n in selected)
                    for r in records
                    if r["call"].step < epoch
                ), "Overlapping epochs unsupported"
                s, d = run_replay(
                    engine,
                    prefix,
                    policy,
                    cap,
                    report["unit"],
                    interval_ms=0,
                    live_profile=profile,
                    conflict_records=records,
                    lifecycle_costs=lifecycle,
                )
                assert d == decisions[: len(d)], (
                    "Prefix replay changes earlier decisions"
                )
                row = dict(
                    policy=policy, epoch=epoch, requests=len(selected), capacity=cap
                )
                for k in [
                    "hits",
                    "misses",
                    "evictions",
                    "no_cache_tool_work_ms",
                    "modeled_service_work_ms",
                ] + (
                    [
                        "no_cache_total_service_work_ms",
                        "modeled_work_excluding_removal_ms",
                        "no_cache_work_excluding_removal_ms",
                        "deferred_removal_work_ms",
                    ]
                    if lifecycle
                    else []
                ):
                    row[k] = s[k] - (previous[k] if previous else 0)
                for k in [
                    "executions",
                    "suffix_replayed_calls",
                    "snapshot_creations",
                    "snapshot_restores",
                    "fresh_environments",
                    "live_environment_resumes",
                ]:
                    row[k] = s["counters"][k] - (
                        previous["counters"][k] if previous else 0
                    )
                for k in [
                    "tool_execution_ms",
                    "snapshot_creation_ms",
                    "snapshot_restore_ms",
                ] + (
                    [
                        "fresh_start_ms",
                        "fixture_setup_ms",
                        "container_teardown_ms",
                        "snapshot_deletion_ms",
                    ]
                    if lifecycle
                    else []
                ):
                    row[k] = s["service_work"][k] - (
                        previous["service_work"][k] if previous else 0
                    )
                row["hit_rate"] = row["hits"] / row["requests"]
                row["retained_bytes_epoch_end"] = s["final_graph"]["bytes"]
                row["retained_snapshot_bytes_epoch_end"] = s["final_graph"][
                    "snapshot_bytes"
                ]
                assert row["executions"] == row["misses"] + row["suffix_replayed_calls"]
                rows.append(row)
                previous = s
            per = [x for x in rows if x["policy"] == policy]
            for k in ["hits", "misses", "evictions", "modeled_service_work_ms"]:
                assert math.isclose(sum(x[k] for x in per), full[k], abs_tol=1e-7)
    finally:
        engine.close()
    data = dict(
        capacity=cap,
        unit=report["unit"],
        epochs=epochs,
        policies=report["policies"],
        rows=rows,
        scope="Training + evaluation tool calls, same fixed 1 GiB storage-proxy budget, same measured-cost replay assumptions as comparison.json.",
        validation="Every prefix decision equals the full replay prefix; epoch counts and costs sum to the existing full-run totals. Cache is not reset at epoch boundaries. All prefixes use the same full-trace conflicting-output exclusion mask.",
        warning="Storage is the retained graph + snapshot archive charge at epoch end, not peak RAM. Outcome/reward changes cannot be inferred from policy replay.",
    )
    (directory / "epoch-metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    with (directory / "epoch-metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return data


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    data = build_epoch_report(a.directory)
    print(json.dumps(data["rows"], indent=2))
