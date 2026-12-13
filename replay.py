"""Replay terminal trajectories using the pinned upstream Rust TVCache graph."""

import argparse
from collections import Counter, defaultdict
import csv
import heapq
import json
from pathlib import Path
import subprocess

from trace_loader import attach_live_costs, load_tool_calls
from read_only import is_read_only

BASE = Path(__file__).resolve().parent
POLICIES = ("LRU", "LFU", "COST", "SIZE", "TCG")


class CacheEngine:
    def __init__(self):
        self.process = subprocess.Popen(
            [str(BASE / "tvcache-engine/target/debug/tvcache-replay-engine")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, op, **fields):
        self.process.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("TVCache replay engine terminated")
        return json.loads(line)

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()
        if self.process.returncode:
            raise RuntimeError("TVCache engine failed")


def prepare_trace(source, phase, read_only=False):
    validated = load_tool_calls(source, phase)
    files = (
        [source]
        if source.is_file()
        else sorted(source.rglob("events.jsonl"))
        or sorted(source.rglob("events-*.jsonl"))
    )
    events = [
        json.loads(line)
        for f in files
        for line in f.read_text().splitlines()
        if line.strip()
    ]
    starts = {
        e["trajectory_id"]: e for e in events if e.get("event") == "trajectory_start"
    }
    selected = {c.request_id: c for c in validated}
    histories = defaultdict(list)
    result = []
    events = sorted(
        (e for e in events if e.get("event") == "tool_call"),
        key=lambda e: (e["trajectory_id"], e["call_index"]),
    )
    for e in events:
        rid = f"{e['trajectory_id']}:{e['call_index']}"
        if rid not in selected:
            continue
        c = selected[rid]
        history = histories[e["trajectory_id"]]
        if e["call_index"] != len(history):
            raise ValueError("Trace must contain complete per-trajectory tool history")
        if history and c.start < history[-1]["call"].end:
            raise ValueError(
                "Overlapping tool calls within one trajectory are unsupported"
            )
        start = starts[e["trajectory_id"]]
        expected = (
            start["root_id"] if not history else history[-1]["event"]["prefix_id"]
        )
        if e["parent_prefix_id"] != expected:
            raise ValueError("Broken state-prefix chain")
        mutating = e.get("state_mutating") is not False
        if (
            read_only
            and e.get("tool") == "bash"
            and is_read_only(e["arguments"].get("command", ""))
        ):
            mutating = False
        stateful_history = [h for h in history if h["mutating"]]
        component = json.dumps(
            dict(tool=e["tool"], arguments=e["arguments"]), sort_keys=True
        )
        row = dict(
            call=c,
            event=e,
            task=c.task + "@" + start["root_id"],
            trajectory=e["trajectory_id"],
            path=[h["component"] for h in stateful_history] + [component],
            component=component,
            mutating=mutating,
        )
        row["history"] = stateful_history + [row]
        history.append(row)
        result.append(row)
    return sorted(
        result, key=lambda r: (r["call"].start, r["call"].end, r["call"].request_id)
    )


def run_replay(
    engine,
    records,
    policy,
    capacity,
    unit="entries",
    fork_ms=None,
    interval_ms=5000,
    snapshot_costs=None,
    live_profile=None,
    conflict_records=None,
    lifecycle_costs=None,
):
    if policy in ("LRU", "LFU") and unit == "bytes" and 0 < capacity < 2048:
        raise ValueError(
            f"{policy} requires at least 2048 bytes for its frequency counters"
        )
    engine.send("reset", policy=policy if capacity else "NONE")
    if snapshot_costs is not None:
        missing = {r["call"].task for r in records} - set(snapshot_costs["tasks"])
        if missing:
            raise ValueError(f"Missing CPU calibration tasks: {sorted(missing)}")
    if snapshot_costs and live_profile:
        raise ValueError("Choose calibration or live measurements, not both")
    costed = snapshot_costs is not None or live_profile is not None
    if lifecycle_costs:
        fields = (
            "fresh_start_ms",
            "fixture_setup_ms",
            "fresh_teardown_ms",
            "restored_teardown_ms",
            "snapshot_delete_ms",
        )
        import math

        for task in {r["call"].task for r in records}:
            values = lifecycle_costs["tasks"][task]
            if any(not math.isfinite(values[k]) or values[k] < 0 for k in fields):
                raise ValueError("Invalid lifecycle cost")
    snapshot_estimates = {}

    def tool_ms(row):
        return row.get("execution_cost_ms", (row["call"].end - row["call"].start) / 1e6)

    work = Counter(
        tool_execution_ms=0.0,
        snapshot_creation_ms=0.0,
        snapshot_restore_ms=0.0,
        gross_hit_tool_ms=0.0,
    )
    if lifecycle_costs:
        work.update(
            dict(
                fresh_start_ms=0.0,
                fixture_setup_ms=0.0,
                container_teardown_ms=0.0,
                snapshot_deletion_ms=0.0,
            )
        )

    def charge_container(task, restored=False):
        if lifecycle_costs:
            costs = lifecycle_costs["tasks"][task]
            if not restored:
                work["fresh_start_ms"] += costs["fresh_start_ms"]
                work["fixture_setup_ms"] += costs["fixture_setup_ms"]
            # Charge eventual teardown once when a container is materialized.
            work["container_teardown_ms"] += costs[
                "restored_teardown_ms" if restored else "fresh_teardown_ms"
            ]

    peak_snapshot_bytes = 0
    live = defaultdict(lambda: dict(path=[], exists=False, debt=0.0))
    variants = defaultdict(set)
    for r in records if conflict_records is None else conflict_records:
        variants[(r["task"], tuple(r["path"]))].add(r["call"].fingerprint)
    conflicts = {k for k, v in variants.items() if len(v) > 1}
    pending = []
    rows = []
    counts = Counter(
        {
            k: 0
            for k in (
                "hits",
                "executions",
                "snapshot_creations",
                "snapshot_restores",
                "suffix_replayed_calls",
                "fresh_environments",
                "live_environment_resumes",
                "missing_parent_insertions",
                "orphan_snapshots_discarded",
                "bypassed_insertions",
                "cost_admission_rejections",
                "baseline_admission_rejections",
                "size_admission_rejections",
                "tcg_admission_rejections",
            )
        }
    )
    groups = {}
    ema = {}
    peak = 0
    tick = records[0]["call"].start + int(interval_ms * 1e6) if interval_ms else None
    seq = 0

    def enforce():
        report = engine.send("evict", capacity=capacity, unit=unit, policy=policy)
        for field in (
            "nodes",
            "bytes",
            "subtrees",
            "snapshots_marked",
            "snapshots_deleted",
        ):
            counts["evicted_" + field] += report[field]
        counts["deferred_snapshots"] = report["snapshots_deferred"]

    def complete(row, resume, lease):
        nonlocal peak, peak_snapshot_bytes
        state = live[row["trajectory"]]
        for h in row["history"][resume:]:
            c = h["call"]
            counts["executions"] += 1
            work["tool_execution_ms"] += tool_ms(h)
            state["debt"] += tool_ms(h)
            state["path"] = h["path"] if h.get("mutating", True) else h["path"][:-1]
            state["exists"] = True
            if capacity == 0:
                continue
            costs = snapshot_costs["tasks"][c.task] if snapshot_costs else None
            if live_profile:
                costs = live_profile["snapshots"].get(c.key)
            # Upstream caches returned values, including nonzero-exit results;
            # exceptions and unstable results are excluded in this trace adapter.
            if (h["task"], tuple(h["path"])) in conflicts or h["event"].get(
                "measurement_status"
            ) == "wrapper_failed_or_timed_out":
                counts["bypassed_insertions"] += 1
                continue
            sid = None
            threshold = (
                (costs["create_ms"] + costs["restore_ms"])
                if costs
                else 2 * ema.get(h["task"], 1000.0)
            )
            admit = (
                (costs is not None and row["call"].end >= costs["available_ns"])
                if live_profile
                else state["debt"] > threshold
            )
            if admit and policy == "COST" and capacity > 0:
                # COST-only admission gate: under capacity pressure, a
                # brand-new candidate (no hit history yet) that wouldn't even
                # beat the weakest thing currently resident would just get
                # evicted again almost immediately -- reject it instead of
                # paying to create it. Eviction-time scoring (what survives
                # once something exists) is unaffected; this only decides
                # whether to bring a new snapshot into existence at all.
                admit = engine.send(
                    "would_admit",
                    task=h["task"],
                    path=h["path"],
                    runtime_ms=int(tool_ms(h)),
                    snapshot_bytes=int(costs["storage_bytes"]) if costs else 0,
                    restore_ms=costs["restore_ms"] if costs else None,
                    capacity=capacity,
                    unit=unit,
                )["admit"]
                if not admit:
                    counts["cost_admission_rejections"] += 1
            elif admit and policy in ("LRU", "LFU") and costs:
                # Baseline admission test, ported from the original paper's
                # stated rule: expected_future_uses * (rebuild_cost -
                # restore_cost) > creation_cost. Unlike COST's gate above,
                # this isn't conditioned on current capacity pressure -- it's
                # a standalone "is creating this snapshot worth it at all"
                # check. expected_future_uses comes from the engine's
                # frequency-sketch estimator (the same one SKETCH's own
                # eviction scoring already relies on).
                admit = engine.send(
                    "would_admit_baseline",
                    task=h["task"],
                    path=h["path"],
                    runtime_ms=int(tool_ms(h)),
                    create_ms=costs["create_ms"],
                    restore_ms=costs["restore_ms"],
                )["admit"]
                if not admit:
                    counts["baseline_admission_rejections"] += 1
            elif admit and policy == "SIZE" and capacity > 0:
                # SIZE-only admission gate, mirroring SIZE's own eviction
                # rule (biggest charged subtree evicted first): under
                # capacity pressure, reject a candidate whose own bytes
                # would already make it the largest thing around -- it
                # would just become the very next eviction target.
                admit = engine.send(
                    "would_admit_size",
                    snapshot_bytes=int(costs["storage_bytes"]) if costs else 0,
                    restore_ms=costs["restore_ms"] if costs else None,
                    capacity=capacity,
                    unit=unit,
                )["admit"]
                if not admit:
                    counts["size_admission_rejections"] += 1
            elif admit and policy == "TCG" and capacity > 0:
                # TCG-only admission gate: a brand-new candidate is always
                # the most recently touched thing that exists, so comparing
                # raw recency against older residents would never reject
                # anything -- use only the structural half of TCG's score
                # (1/(depth+1) for a brand-new leaf, since it has no
                # descendants yet) against the weakest structural standing
                # among residents instead.
                admit = engine.send(
                    "would_admit_tcg",
                    path=h["path"],
                    snapshot_bytes=int(costs["storage_bytes"]) if costs else 0,
                    restore_ms=costs["restore_ms"] if costs else None,
                    capacity=capacity,
                    unit=unit,
                )["admit"]
                if not admit:
                    counts["tcg_admission_rejections"] += 1
            if h.get("mutating", True) and admit:
                counts["snapshot_creations"] += 1
                if lifecycle_costs:
                    work["snapshot_deletion_ms"] += lifecycle_costs["tasks"][c.task][
                        "snapshot_delete_ms"
                    ]
                if costs:
                    work["snapshot_creation_ms"] += costs["create_ms"]
                sid = f"snapshot-{counts['snapshot_creations']:012d}"
                if costs:
                    snapshot_estimates[sid] = costs
                state["debt"] = 0.0
                if fork_ms is not None:
                    ema[h["task"]] = engine.send(
                        "fork", task=h["task"], ms=max(1, int(fork_ms))
                    )["ema_ms"]
            value = json.dumps(h["event"]["result"], sort_keys=True)
            inserted = engine.send(
                "insert",
                task=h["task"],
                path=h["path"],
                value=value,
                restore_ms=costs["restore_ms"] if costs and sid else None,
                sandbox_id=sid,
                snapshot_bytes=int(costs["storage_bytes"]) if costs and sid else 0,
                runtime_ms=int(tool_ms(h)),
            )
            if not inserted["inserted"]:
                counts["missing_parent_insertions"] += 1
            if sid and not inserted["snapshot_inserted"]:
                counts["orphan_snapshots_discarded"] += 1
            if interval_ms == 0 or capacity == 0:
                enforce()
            stats = engine.send("stats")
            peak = max(peak, stats["nodes" if unit == "entries" else "bytes"])
            peak_snapshot_bytes = max(peak_snapshot_bytes, stats["snapshot_bytes"])
        if lease:
            counts["evicted_snapshots_deleted"] += engine.send(
                "unref", task=row["task"], sandbox_id=lease
            )["deleted"]

    def advance(now):
        nonlocal tick
        while pending or (tick is not None and tick <= now):
            next_end = pending[0][0] if pending else float("inf")
            next_tick = tick if tick is not None else float("inf")
            if min(next_end, next_tick) > now:
                break
            if next_end <= next_tick:
                _, _, r, depth, lease = heapq.heappop(pending)
                complete(r, depth, lease)
            else:
                enforce()
                tick += int(interval_ms * 1e6)

    for i, r in enumerate(records):
        c = r["call"]
        advance(c.start)
        found = engine.send("find", task=r["task"], path=r["path"])
        conflict = (r["task"], tuple(r["path"])) in conflicts
        hit = found["hit"] and not conflict
        lease = found["sandbox_id"]
        resume = 0
        restored = False
        if hit:
            counts["hits"] += 1
            work["gross_hit_tool_ms"] += tool_ms(r)
            if lease:
                counts["evicted_snapshots_deleted"] += engine.send(
                    "unref", task=r["task"], sandbox_id=lease
                )["deleted"]
        else:
            state = live[r["trajectory"]]
            usable = (
                state["exists"] and r["path"][: len(state["path"])] == state["path"]
            )
            live_depth = len(state["path"]) if usable else 0
            snapshot_depth = len(found["sandbox_path"] or [])
            # Never resume beyond the current call when its value is unavailable.
            if lease and live_depth < snapshot_depth < len(r["path"]):
                resume = snapshot_depth
                restored = True
                counts["snapshot_restores"] += 1
                charge_container(c.task, restored=True)
                if live_profile:
                    work["snapshot_restore_ms"] += snapshot_estimates[lease][
                        "restore_ms"
                    ]
                elif snapshot_costs:
                    work["snapshot_restore_ms"] += snapshot_costs["tasks"][c.task][
                        "restore_ms"
                    ]
                state.update(path=r["path"][:resume], exists=True, debt=0.0)
                if fork_ms is not None:
                    ema[r["task"]] = engine.send(
                        "fork", task=r["task"], ms=max(1, int(fork_ms))
                    )["ema_ms"]
            elif usable:
                resume = live_depth
                counts["live_environment_resumes"] += 1
            else:
                charge_container(c.task)
                counts["fresh_environments"] += 1
                state.update(path=[], exists=True, debt=0.0)
            counts["suffix_replayed_calls"] += max(0, len(r["path"]) - resume - 1)
            # Hold a restore lease through this miss's recorded completion. This
            # is conservative when real fork duration is unknown.
            if lease and not restored:
                counts["evicted_snapshots_deleted"] += engine.send(
                    "unref", task=r["task"], sandbox_id=lease
                )["deleted"]
                lease = None
            seq += 1
            heapq.heappush(pending, (c.end, seq, r, resume, lease))
        group = (c.step, c.phase, c.policy_version)
        if group not in groups:
            groups[group] = dict(
                step=c.step,
                phase=c.phase,
                policy_version=c.policy_version,
                requests=0,
                hits=0,
            )
        groups[group]["requests"] += 1
        groups[group]["hits"] += int(hit)
        stats = engine.send("stats")
        rows.append(
            dict(
                request_index=i,
                request_id=c.request_id,
                task_id=c.task,
                start_ns=c.start,
                end_ns=c.end,
                training_step=c.step,
                phase=c.phase,
                policy_version=c.policy_version,
                hit=hit,
                cumulative_hits=counts["hits"],
                snapshot_restore=restored,
                resume_depth=resume,
                resident_entries=stats["nodes"],
                resident_graph_bytes=stats["graph_bytes"],
                resident_charged_bytes=stats["bytes"],
                policy_metadata_bytes=stats.get("policy_metadata_bytes", 0),
                resident_snapshot_storage_bytes=stats["snapshot_bytes"]
                if costed
                else None,
            )
        )
    advance(max(r["call"].end for r in records))
    enforce()
    for g in groups.values():
        g["misses"] = g["requests"] - g["hits"]
        g["hit_rate"] = g["hits"] / g["requests"]
    stats = engine.send("stats")
    baseline_ms = sum(tool_ms(r) for r in records)
    modeled_ms = sum(v for k, v in work.items() if k != "gross_hit_tool_ms")
    baseline_total = baseline_ms
    if lifecycle_costs:
        trajectory_tasks = {r["trajectory"]: r["call"].task for r in records}
        baseline_total += sum(
            sum(
                lifecycle_costs["tasks"][t][k]
                for k in ("fresh_start_ms", "fixture_setup_ms", "fresh_teardown_ms")
            )
            for t in trajectory_tasks.values()
        )
    summary = dict(
        policy=policy,
        capacity=capacity,
        unit=unit,
        mode="tvcache",
        requests=len(records),
        hits=counts["hits"],
        misses=len(records) - counts["hits"],
        hit_rate=counts["hits"] / len(records),
        evictions=counts["evicted_nodes"],
        peak_resident_size=peak,
        groups=list(groups.values()),
        counters=dict(counts),
        final_graph=stats,
        snapshot_operation_cost_ms=(
            work["snapshot_creation_ms"] + work["snapshot_restore_ms"]
        )
        if costed
        else None
        if fork_ms is None
        else fork_ms * (counts["snapshot_creations"] + counts["snapshot_restores"]),
        snapshot_storage_bytes=stats["snapshot_bytes"] if costed else None,
        peak_snapshot_storage_bytes=peak_snapshot_bytes if costed else None,
        calibration_used=costed,
        service_work=dict(work)
        if costed
        else {**dict(work), "snapshot_creation_ms": None, "snapshot_restore_ms": None},
        no_cache_tool_work_ms=baseline_ms,
        modeled_service_work_ms=modeled_ms if costed else None,
        modeled_service_work_saved_ms=baseline_total - modeled_ms if costed else None,
    )
    if lifecycle_costs:
        cleanup_ms = work["container_teardown_ms"] + work["snapshot_deletion_ms"]
        baseline_cleanup = sum(
            lifecycle_costs["tasks"][t]["fresh_teardown_ms"]
            for t in trajectory_tasks.values()
        )
        summary.update(
            no_cache_total_service_work_ms=baseline_total,
            lifecycle_costs_included=True,
            modeled_work_excluding_removal_ms=modeled_ms - cleanup_ms,
            no_cache_work_excluding_removal_ms=baseline_total - baseline_cleanup,
            deferred_removal_work_ms=cleanup_ms,
        )
    return summary, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--capacities", type=int, nargs="+", default=[0, 8, 16, 32, 64, 128, 256, 512]
    )
    p.add_argument("--detail-capacity", type=int, default=32)
    p.add_argument("--unit", choices=["entries", "bytes"], default="entries")
    p.add_argument("--phase", choices=["all", "training", "evaluation"], default="all")
    p.add_argument(
        "--fork-ms",
        type=float,
        help="Explicit hypothetical fork cost; default unknown, using upstream 1-second initial admission estimate",
    )
    p.add_argument(
        "--interval-ms",
        type=int,
        default=5000,
        help="Background eviction cadence; zero enforces after each insert",
    )
    p.add_argument(
        "--snapshot-costs",
        type=Path,
        help="Validated CPU calibration JSON; missing tasks are rejected",
    )
    p.add_argument(
        "--lifecycle-costs",
        type=Path,
        help="Measured task medians for fresh startup, fixtures, teardown and image deletion",
    )
    p.add_argument(
        "--live-measurements",
        action="store_true",
        help="Use live replay export costs and fixed measured snapshot candidates",
    )
    p.add_argument(
        "--policies",
        nargs="+",
        choices=list(POLICIES),
        default=list(POLICIES),
    )
    p.add_argument(
        "--read-only",
        action="store_true",
        help="Classify simple ls/pwd/cat as stateless; retain state-dependent lookup",
    )
    a = p.parse_args()
    if min(a.capacities + [a.detail_capacity, a.interval_ms]) < 0 or (
        a.fork_ms is not None and a.fork_ms < 0
    ):
        p.error("Parameters cannot be negative")
    pin = json.loads((BASE / "vendor-source.json").read_text())
    vendor_dir = BASE / "vendor/tvcache-rust"
    if (vendor_dir / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(vendor_dir), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != pin["commit"]:
            raise ValueError("Upstream commit differs from vendor-source.json")
        if subprocess.check_output(
            ["git", "-C", str(vendor_dir), "status", "--porcelain"],
            text=True,
        ).strip():
            raise ValueError("Upstream clone must be unmodified")
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--manifest-path",
            str(BASE / "tvcache-engine/Cargo.toml"),
        ],
        check=True,
    )
    records = prepare_trace(a.trace, a.phase, a.read_only)
    summaries = []
    details = {}
    a.out.mkdir(parents=True, exist_ok=True)
    snapshot_costs = (
        json.loads(a.snapshot_costs.read_text()) if a.snapshot_costs else None
    )
    lifecycle_costs = (
        json.loads(a.lifecycle_costs.read_text()) if a.lifecycle_costs else None
    )
    if lifecycle_costs and not a.live_measurements:
        p.error("Lifecycle measurements require --live-measurements")
    live_profile = None
    if a.live_measurements:
        live_profile = attach_live_costs(records, a.trace)
    elif any(
        r["event"].get("measurement_status") == "live_cache_request" for r in records
    ):
        raise ValueError(
            "Live-cache traces require --live-measurements; request latency is not execution cost"
        )
    engine = CacheEngine()
    try:
        for policy in dict.fromkeys(a.policies):
            for cap in sorted(set(a.capacities + [a.detail_capacity])):
                s, rows = run_replay(
                    engine,
                    records,
                    policy,
                    cap,
                    a.unit,
                    a.fork_ms,
                    a.interval_ms,
                    snapshot_costs,
                    live_profile,
                    lifecycle_costs=lifecycle_costs,
                )
                summaries.append(s)
                print(
                    policy,
                    cap,
                    "hits",
                    s["hits"],
                    "misses",
                    s["misses"],
                    "evicted nodes",
                    s["evictions"],
                )
                if cap == a.detail_capacity:
                    details[policy] = rows
                    with (a.out / f"{policy.lower()}-requests.csv").open(
                        "w", newline=""
                    ) as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
    finally:
        engine.close()
    report = dict(
        backend="upstream-tvcache-graph",
        upstream=pin,
        trace=str(a.trace.resolve()),
        mode="tvcache",
        phase=a.phase,
        detail_capacity=a.detail_capacity,
        unit=a.unit,
        interval_ms=a.interval_ms,
        fork_ms=a.fork_ms,
        policies=list(dict.fromkeys(a.policies)),
        snapshot_calibration=snapshot_costs,
        live_profile=live_profile,
        additional_policies={
            "TCG": "Purely structural score, no hit counts or runtime at all: recent_touch * (whole_subtree_descendant_count + 1) / (path_depth + 1) for each candidate subtree. Descendant count covers the entire subtree (every node beneath the candidate), not just its direct children. Directly implements the original paper eviction heuristic (node depth and number of children) plus subtree recency. Higher score survives longer: bigger, shallower, more-recently-touched subtrees are protected first.",
        },
        cost_model="COST retains sum((1+past exact hits)*last observed tool ms)/subtree charged bytes; SIZE evicts largest charged subtree. Snapshot storage uses calibrated archive-byte proxy. Snapshot bytes in COST's charge are additionally discounted by restore_ms/rebuild_ms (root-to-node path tool-ms sum -- what restoring the snapshot actually avoids replaying, not just the subtree below it) when a restore cost is known, capped at no discount -- a snapshot that restores for a fraction of what rebuilding its path would cost is charged only that fraction of its bytes, so cheap-to-restore snapshots survive evictions an equally large but non-discounted answer would not. Unknown restore cost falls back to the full byte charge. COST also gates admission: when the cache is already at or over capacity, a brand-new candidate (no hit history yet) is only created if its own projected score would beat the lowest score currently resident; otherwise it's rejected outright rather than paying full creation cost just to be evicted again almost immediately (see snapshot_admission and the cost_admission_rejections counter). This admission gate applies to COST only -- every other policy admits exactly as it always has. LRU and LFU use a separate admission test, ported directly from the original paper's stated rule: expected_future_uses * (rebuild_cost - restore_cost) > creation_cost, where expected_future_uses comes from the same frequency-sketch estimator SKETCH's own eviction scoring relies on (self.frequency: minimum of four 256-counter rows, all lookups including misses), rebuild_cost is the root-to-candidate replay cost, and restore_cost falls back to rebuild_cost (zero assumed savings, never admitted) when unmeasured. Unlike COST's gate, this one is unconditional on capacity pressure -- it always runs when cost data is available (see baseline_admission_rejections counter). LRU and LFU therefore also pay the SKETCH policy's 2048-byte frequency-counter charge against the byte budget, same as SKETCH itself. SIZE and TCG each get a capacity-aware gate shaped like COST's but using their own ranking: SIZE rejects a candidate under capacity pressure if its bytes would already make it the largest thing resident (SIZE's own eviction target); TCG rejects a candidate if its structural value alone -- node_count/(depth+1) with the recency factor stripped out, since a brand-new candidate is always the most recently touched thing that exists and so could never lose on raw recency -- is weaker than the weakest structural standing among residents (see size_admission_rejections and tcg_admission_rejections counters).",
        cost_reporting="Additive tool + create + restore service work, not elapsed RL speedup. Excludes lookup, deletion, orchestration and live sandbox setup; timestamps remain fixed.",
        read_only_classification=a.read_only,
        stateless_calls=sum(not r["mutating"] for r in records),
        assumptions=[
            "Actual upstream ToolCallGraph insert/find/accounting/reference/fork-EMA code; custom subtree policy ranking.",
            "Recorded arrivals and completion times are fixed; replay suffix insertions are grouped at the miss completion.",
            "Snapshot handles are simulated. Task-median create/restore costs and archive-byte storage proxy are charged when calibration is supplied; otherwise unknown costs remain null.",
            "Client behavior is a terminal-only replay adapter: lazy live state, deepest ancestor resume, suffix replay, threshold=calibrated create+restore when provided, otherwise 2*fork EMA.",
            "No TTL supplied by these traces. Background eviction targets the high watermark, matching the pinned upstream policy.",
            "Conflicting results and wrapper failures bypass insertion; other returned results, including nonzero exits, can be cached.",
            "Restore leases held through recorded miss completion; physical reclamation deferred while referenced.",
            "Graph bytes use upstream Node accounting; calibrated retained/deferred snapshots add an archive-byte storage proxy. Physical image sharing and allocator overhead remain unknown.",
        ],
        summaries=summaries,
    )
    if live_profile:
        report["snapshot_admission"] = (
            "Fixed observed candidate prefixes, no earlier than recorded admission; same eligibility for all policies except COST/SIZE/TCG (each rejects, under capacity pressure, a candidate that wouldn't beat the weakest resident subtree under that policy's own ranking) and LRU/LFU (the original paper's unconditional expected-uses-times-savings-exceeds-creation-cost rule) -- see cost_model. Re-creation charged after eviction."
        )
        report["assumptions"] = [
            "Actual pinned upstream graph and reference handling; custom subtree eviction policies listed in this report.",
            "Recorded arrivals/completions fixed; result hits do not advance the live environment; misses restore ancestors or replay missing stateful prefixes.",
            live_profile["admission"],
            live_profile["costs"],
            f"{len(live_profile['snapshots'])} measured snapshot candidate prefixes. Unobserved candidates are not invented; this isolates eviction under trace-derived admission.",
            "Storage budget charges graph bytes plus allocated archive bytes, not measured RAM or imported-image physical storage.",
            "No TTL. Verifier/inference/fresh-container startup/lookup/deletion/instrumentation costs not modeled; no end-to-end speedup claim.",
            "Training and evaluation tool calls are included as selected; model updates do not invalidate unchanged tool state.",
            "Conflicting recorded results bypass insertion. Future reuse is not used in eviction scores. Measurement medians are offline calibration estimates.",
        ]
    if lifecycle_costs:
        report["lifecycle_calibration"] = lifecycle_costs
        report["cost_reporting"] = (
            "Additive execution + snapshot create/restore + fresh startup + fixture setup + container teardown + snapshot-image deletion. Teardown/deletion charged once at resource creation, including final cleanup; not elapsed RL time."
        )
        report["assumptions"] = [
            x for x in report["assumptions"] if not x.startswith("No TTL. Verifier")
        ]
        report["assumptions"] += [
            "Measured CPU task medians estimate lifecycle work. Restore startup is already included and is not charged twice. Eventual removal charged at creation, not a modeled cleanup schedule. Lookup, verifier execution, inference, snapshot archive unlink and instrumentation excluded."
        ]
    (a.out / "classification.json").write_text(
        json.dumps(
            [
                dict(
                    request_id=r["call"].request_id,
                    command=r["event"]["arguments"]["command"],
                    stateless=not r["mutating"],
                )
                for r in records
            ],
            indent=2,
        )
        + "\n"
    )
    (a.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (a.out / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "policy",
                "capacity",
                "unit",
                "requests",
                "hits",
                "misses",
                "hit_rate",
                "evictions",
                "peak_resident_size",
                "no_cache_tool_work_ms",
                "modeled_service_work_ms",
                "modeled_service_work_saved_ms",
                "snapshot_operation_cost_ms",
                "peak_snapshot_storage_bytes",
                "modeled_work_excluding_removal_ms",
                "no_cache_work_excluding_removal_ms",
                "deferred_removal_work_ms",
                "no_cache_total_service_work_ms",
            ],
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(summaries)


if __name__ == "__main__":
    main()
