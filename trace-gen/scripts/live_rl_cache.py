"""Opt-in live TVCache integration for the single-node terminal RL agent.

One cache server per run; one agent-loop worker, with bounded concurrent rollouts.
The filesystem Sandbox is the CPU-validated implementation. No mock cache handles.
"""

import asyncio
import contextvars
import json
import os
import re
import shlex
import time
from pathlib import Path
from tvclient import TvcacheToolExecutor
from tvclient.tool_call import TestToolCall
import live_tvcache_cpu as core
from collect import ROOT
from measured_exec import execute_measured

_CAPTURE = contextvars.ContextVar("live_cache_capture", default=None)
_GATE = None
_PREPARED = None


def initialize():
    global _GATE, _PREPARED
    if _GATE is not None:
        return
    run = Path(os.environ["TB1_FULL_RUN"])
    _PREPARED = json.loads((run / "prepared.json").read_text())
    core.OUTPUT = run
    core.CONFIG = {
        t: {
            "image": r["image"],
            "env": r["live_cache"].get("env", {}),
            **(
                {"wheelhouse": Path(r["live_cache"]["wheelhouse"])}
                if r["live_cache"].get("wheelhouse")
                else {}
            ),
        }
        for t, r in _PREPARED.items()
    }

    def log(event, **fields):
        row = dict(event=event, timestamp_ns=time.time_ns(), **core.CONTEXT.get())
        row.update(fields)
        with (run / f"cache-events-{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        capture = _CAPTURE.get()
        if capture is not None:
            capture.append(row)

    core.emit = log
    _GATE = asyncio.Semaphore(int(os.environ.get("TB1_LIVE_CONCURRENCY", "2")))


def gate():
    initialize()
    return _GATE


class RLSandbox(core.PodmanFilesystemSandbox):
    async def start(self):
        restoring = self.env_id is not None
        if restoring and self.env_id not in core.SNAPSHOTS:
            assert re.fullmatch(r"snapshot-[0-9a-f]{32}", self.env_id), (
                "Invalid snapshot handle"
            )
            metadata = json.loads((core.OUTPUT / (self.env_id + ".json")).read_text())
            assert metadata["task"] == self.task_name, (
                "Snapshot belongs to another task"
            )
            core.SNAPSHOTS[self.env_id] = metadata
        await super().start()
        if not restoring:
            await core.pm(
                "cp",
                _PREPARED[self.task_name]["live_cache"]["fixture_dir"],
                self.env_id + ":/opt/pilot",
            )

    async def execute(self, call):
        if isinstance(call, TestToolCall):
            row = _PREPARED[self.task_name]
            config = row["task_config"]
            if row["live_cache"].get("tests_dir"):
                await core.pm(
                    "cp", row["live_cache"]["tests_dir"], self.env_id + ":/tests"
                )
            command = shlex.join(config["verifier_command"])
            kind = "verifier_execution"
            timeout = 120
        else:
            command = call.command
            kind = "tool_execution"
            timeout = 45
        result = await asyncio.to_thread(
            execute_measured, self.env_id, command, timeout
        )
        core.emit(kind, container=self.env_id, command=command, **result)
        if result["measurement_status"] != "measured":
            raise RuntimeError(
                "Sandbox command wrapper timed out or failed: "
                + json.dumps(result["result"])[-1000:]
            )
        # Nonzero command exits are observations, not infrastructure failures.
        return json.dumps(result["result"], sort_keys=True)


class LiveSession:
    def __init__(self, task, identity):
        initialize()
        self.task = task
        self.identity = identity
        self.history = []
        self.ex = TvcacheToolExecutor(RLSandbox, core.Command, task)
        self.ex.client = core.LoggedClient()

    async def start(self):
        await self.ex.__aenter__()

    async def request(self, command=None, verify=False):
        token = core.CONTEXT.set(self.identity)
        rows = []
        capture = _CAPTURE.set(rows)
        start = time.time_ns()
        timer = time.perf_counter()
        before = self.ex.total_executions
        try:
            if verify:
                value = await self.ex.test(self.history)
            else:
                self.history.append(core.Command(command))
                value = await self.ex.lookup_or_execute(self.history)
            elapsed = (time.perf_counter() - timer) * 1000
            executions = [
                r
                for r in rows
                if r["event"] in ("tool_execution", "verifier_execution")
            ]
            return dict(
                start_ns=start,
                end_ns=time.time_ns(),
                execution_ms=elapsed,
                result=json.loads(value),
                resource_usage=executions[-1]["resource_usage"] if executions else None,
                measurement_status="live_cache_request",
                cache_status="hit" if self.ex.total_executions == before else "miss",
                actual_executions=self.ex.total_executions - before,
                actual_restores=sum(r["event"] == "sandbox_restore" for r in rows),
                timing_scope="request wall time including lookup, restore, execution, snapshot and instrumentation; resource counters only last executed tool",
            )
        finally:
            _CAPTURE.reset(capture)
            core.CONTEXT.reset(token)

    async def close(self):
        token = core.CONTEXT.set(self.identity)
        try:
            await self.ex.close()
        finally:
            core.CONTEXT.reset(token)
