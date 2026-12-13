"""Load recorded tool-call traces and attach measured live-cache cost profiles."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics


@dataclass(frozen=True)
class ToolCall:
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
    phase: str = "unknown"
    policy_version: int | None = None

    @property
    def cache_key(self) -> tuple[str, str]:
        return (self.task, self.key)


def load_tool_calls(source: Path, phase: str = "all") -> list[ToolCall]:
    """Read one raw run or exported trace directory and reject duplicate requests."""
    if source.is_file():
        files = [source]
    else:
        exported = sorted(source.rglob("events.jsonl"))
        raw = sorted(source.rglob("events-*.jsonl"))
        if exported and raw:
            raise ValueError(
                "Input mixes raw and exported events. Select one trace directory."
            )
        files = exported or raw
    if not files:
        raise ValueError(f"No event files found in {source}")

    calls: list[ToolCall] = []
    seen: set[tuple[str, int]] = set()
    for file in files:
        with file.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if event.get("event") != "tool_call":
                        continue
                    if phase != "all" and event.get("phase") != phase:
                        continue
                    identity = (event["trajectory_id"], event["call_index"])
                    if identity in seen:
                        raise ValueError(
                            f"Duplicate request {identity}; do not combine copies of a trace"
                        )
                    seen.add(identity)
                    result = event["result"]
                    encoded = json.dumps(
                        result,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode()
                    start, end = event["start_ns"], event["end_ns"]
                    size = event.get("result_bytes", len(encoded))
                    if (
                        any(type(x) is not int for x in (start, end, size))
                        or start < 0
                        or end < start
                        or size < 0
                    ):
                        raise ValueError(
                            "Expected nonnegative integer timestamps/size, with end >= start"
                        )
                    key = event["cache_key"]
                    if not isinstance(key, str) or not key:
                        raise ValueError(
                            "A nonempty state-aware cache_key is required; commands alone are unsafe"
                        )
                    fingerprint = hashlib.sha256(encoded).hexdigest()
                    calls.append(
                        ToolCall(
                            request_id=f"{identity[0]}:{identity[1]}",
                            task=str(event["task_id"]),
                            key=key,
                            start=start,
                            end=end,
                            size=size,
                            fingerprint=fingerprint,
                            successful=result.get("exit_code") == 0,
                            mutating=event.get("state_mutating") is not False,
                            step=event.get("training_step"),
                            phase=event.get("phase", "unknown"),
                            policy_version=event.get("policy_version"),
                        )
                    )
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{file}:{line_number}: {error}") from error
    if not calls:
        raise ValueError("No tool calls match the selected phase")
    return sorted(calls, key=lambda call: (call.start, call.end, call.request_id))


def attach_live_costs(records: list[dict], source: Path) -> dict:
    """Attach measured execution, snapshot creation, and restore costs from replay/."""
    directory = source / "replay"
    requests = {
        f"{row['trajectory_id']}:{row['prefix_depth'] - 1}": row
        for row in map(
            json.loads, (directory / "requests.jsonl").read_text().splitlines()
        )
    }
    for row in records:
        measured = requests[row["call"].request_id]
        if measured["key"] != row["call"].key or measured["execution_cost_ms"] is None:
            raise ValueError("Missing or mismatched measured execution cost")
        row["execution_cost_ms"] = measured["execution_cost_ms"]

    restorations = list(
        map(json.loads, (directory / "restores.jsonl").read_text().splitlines())
    )
    by_snapshot: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[float]] = defaultdict(list)
    for restore in restorations:
        if not restore["verified"]:
            raise ValueError("Unverified restore")
        by_snapshot[restore["snapshot_id"]].append(restore["restore_ms"])
        by_task[restore["task_id"]].append(restore["restore_ms"])

    snapshots = {}
    for snap in map(
        json.loads, (directory / "snapshots.jsonl").read_text().splitlines()
    ):
        if not snap["attached_prefix_key"]:
            raise ValueError("Snapshot prefix unavailable")
        samples = by_snapshot[snap["snapshot_id"]] or by_task[snap["task_id"]]
        if not samples:
            raise ValueError("No measured restore cost for task")
        snapshots[snap["attached_prefix_key"]] = dict(
            create_ms=snap["create_ms"],
            restore_ms=statistics.median(samples),
            storage_bytes=snap["archive_allocated_bytes"],
            available_ns=snap["available_ns"],
            restore_cost_source=(
                "same snapshot median"
                if by_snapshot[snap["snapshot_id"]]
                else "task median estimate (snapshot never restored)"
            ),
            observed_snapshot_id=snap["snapshot_id"],
        )

    return dict(
        snapshots=snapshots,
        admission=(
            "Fixed observed snapshot prefixes, eligible no earlier than their "
            "recorded admission. No unmeasured snapshot candidates."
        ),
        costs=(
            "Measured exact-prefix execution references; snapshot creation and "
            "allocated archive bytes measured; restoration uses snapshot median "
            "or explicit task-median fallback."
        ),
    )
