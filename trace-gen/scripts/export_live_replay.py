"""Export observed requests and snapshot costs without treating hit latency as compute cost."""

import argparse
import json
import collections
from pathlib import Path


def export(run):
    load = lambda pattern: [
        json.loads(l)
        for p in run.glob(pattern)
        for l in p.read_text().splitlines()
        if l.strip()
    ]
    agent = load("events-*.jsonl")
    cache = load("cache-events-*.jsonl")
    calls = sorted(
        (e for e in agent if e["event"] == "tool_call"),
        key=lambda e: (e["start_ns"], e["trajectory_id"], e["call_index"]),
    )
    by_trajectory = collections.defaultdict(dict)
    for c in calls:
        by_trajectory[c["trajectory_id"]][c["call_index"]] = c
    measured = {}
    requests = []
    snapshots = []
    restores = []
    for i, c in enumerate(calls):
        events = [
            e
            for e in cache
            if e.get("trajectory_id") == c["trajectory_id"]
            and c["start_ns"] <= e["timestamp_ns"] <= c["end_ns"]
        ]
        executions = [
            e
            for e in events
            if e["event"] == "tool_execution"
            and e["command"] == c["arguments"]["command"]
        ]
        current = (
            max(executions, key=lambda e: e["timestamp_ns"]) if executions else None
        )
        if current:
            measured[c["cache_key"]] = {
                "execution_ms": current["execution_ms"],
                "request_index": i,
                "timestamp_ns": current["timestamp_ns"],
                "resource_usage": current["resource_usage"],
            }
        source = measured.get(c["cache_key"])
        lookups = [e for e in events if e["event"] == "cache_lookup"]
        requests.append(
            dict(
                request_index=i,
                task_id=c["task_id"],
                trajectory_id=c["trajectory_id"],
                training_step=c["training_step"],
                epoch=c["epoch"],
                phase=c["phase"],
                policy_version=c["policy_version"],
                tool=c["tool"],
                arguments=c["arguments"],
                key=c["cache_key"],
                parent_key=c["parent_prefix_id"],
                prefix_depth=c["call_index"] + 1,
                start_ns=c["start_ns"],
                end_ns=c["end_ns"],
                observed_status=c["cache_status"],
                observed_request_ms=c["execution_ms"],
                execution_cost_ms=None if source is None else source["execution_ms"],
                execution_cost_source="measured_this_request"
                if current
                else ("prior_measurement_same_prefix" if source else "unknown"),
                execution_measurement=source,
                result_bytes=c["result_bytes"],
                result_sha256=c["result_sha256"],
                exit_code=c["result"]["exit_code"],
                actual_executions=c["actual_executions"],
                actual_restores=c["actual_restores"],
                lookup_ms=sum(e["lookup_ms"] for e in lookups),
                state_scope="conservative exact command prefix; filesystem, environment and fixed cwd",
            )
        )
    for e in cache:
        if e["event"] != "snapshot_create":
            continue
        inserts = [
            x
            for x in cache
            if x["event"] == "cache_insert"
            and x.get("snapshot_id") == e["snapshot_id"]
            and x.get("sandbox_inserted")
        ]
        ins = min(inserts, key=lambda x: x["timestamp_ns"]) if inserts else None
        source = (
            None
            if ins is None
            else by_trajectory[e["trajectory_id"]].get(ins["depth"] - 1)
        )
        snapshots.append(
            dict(
                snapshot_id=e["snapshot_id"],
                task_id=e["task_id"],
                training_step=e["training_step"],
                policy_version=e["policy_version"],
                created_ns=e["timestamp_ns"],
                available_ns=None if ins is None else ins["timestamp_ns"],
                attached_prefix_key=None if source is None else source["cache_key"],
                prefix_depth=None if ins is None else ins["depth"],
                create_ms=e["create_ms"],
                export_ms=e["export_ms"],
                import_ms=e["import_ms"],
                archive_bytes=e["archive_bytes"],
                archive_allocated_bytes=e["archive_allocated_bytes"],
                physical_image_bytes=e.get("physical_image_bytes"),
                process_state_preserved=False,
            )
        )
    for e in cache:
        if e["event"] == "sandbox_restore":
            restores.append(
                {
                    k: e.get(k)
                    for k in (
                        "snapshot_id",
                        "task_id",
                        "trajectory_id",
                        "training_step",
                        "phase",
                        "policy_version",
                        "timestamp_ns",
                        "restore_ms",
                        "verified",
                        "app_files_equal",
                        "cwd_env_equal",
                    )
                }
            )
    out = run / "replay"
    out.mkdir(exist_ok=True)
    for name, rows in [
        ("requests", requests),
        ("snapshots", snapshots),
        ("restores", restores),
    ]:
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in rows)
        )
    manifest = dict(
        schema_version=1,
        source_run=run.name,
        requests=len(requests),
        observed_hits=sum(e["observed_status"] == "hit" for e in requests),
        unknown_execution_costs=sum(e["execution_cost_ms"] is None for e in requests),
        snapshots=len(snapshots),
        restores=len(restores),
        caveats=[
            "This is an observed live-cache trace, not a simulator outcome.",
            "execution_cost_ms is the latest preceding measurement for the exact stateful prefix, not the hit request latency; it is an estimate for a counterfactual re-execution.",
            "Requests include training and evaluation; preserve phase labels or filter explicitly.",
            "Snapshot archive bytes are measured; physical imported-image storage is unknown. Do not treat these as interchangeable.",
            "Only admitted snapshots have measured creation costs. Missing candidate snapshot costs are unknown, not zero.",
            "Command-prefix replay must preserve state dependencies and replay uncached ancestors or restore a retained ancestor; a result hit alone does not materialize state.",
            "Measured costs include instrumentation and differ in scope; do not blindly add request wall time to its component costs.",
            "Backend captures filesystem/env/fixed cwd, not process memory. Initial task fixtures and verifier contract must match.",
            "Pipeline verifier checks the output report, not input-database immutability.",
            "Two controlled-prefix tasks with collection-time eviction disabled; no natural-workload generalization.",
        ],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "README.md").write_text("""# Live RL trace replay handoff

- `requests.jsonl`: chronological model tool requests, exact stateful prefix keys,
  parent keys, epoch/phase/policy version, output sizes and measured cost provenance.
- `snapshots.jsonl`: actual admitted snapshots, attached prefixes, availability time,
  creation cost and archive size. Imported-image physical storage is unknown.
- `restores.jsonl`: real restore timings and state-check outcomes.
- `manifest.json`: counts and limitations. Raw events and weight-update evidence
  remain in the parent run folder.

Replay the same ordered requests under each policy and memory budget. Keep result
entries and sandbox snapshots distinct. A result hit can return an observation
without a sandbox; a later miss must restore a retained ancestor or re-execute
the missing prefix. Respect snapshot availability and state dependencies.

Use `execution_cost_ms` for a command's estimated re-execution cost, with its
measurement provenance. `observed_request_ms` is the original live request latency,
including cache/backend work: do not use it as uncached compute cost, or add it to
its own components. Missing snapshot/cost measurements are unknown, not zero.
Result bytes exclude graph/allocator overhead; archive bytes are not total image
storage. Declare the accounting model and budget units used in comparisons.

Report result hits, environment restores, executions/replayed ancestors, creation
cost, restore cost, retained bytes and estimated total tool time separately. State
whether evaluation requests are included. Filter by epoch/policy version to study
reuse as weights change; a skipped update does not create a new policy version.

This is one live-cache collection with two deliberately shared-prefix workloads,
not separate RL training runs under LRU/LFU or a measured uncached speedup. Static
replay assumes cached results preserve outputs and does not model changes to the
model's future decisions or training dynamics under a different cache policy.
""")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    print(json.dumps(export(p.parse_args().run), indent=2))
