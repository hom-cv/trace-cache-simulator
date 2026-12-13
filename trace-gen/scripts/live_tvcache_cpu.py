"""Scripted CPU acceptance test of real TVCache + Podman filesystem restores.

No model, no GPUs. Uses unmodified tvclient executor and pinned upstream TCP server.
The data pipeline is custom; fix-pandas-version uses its upstream verifier.
"""

import argparse
import asyncio
import contextvars
import hashlib
import json
import os
import shlex
import socket
import tempfile
import time
import uuid
from pathlib import Path
from tvclient import Sandbox, ToolCall, TvcacheToolExecutor, TVCacheClient
from collect import ROOT, podman, image_metadata, app_fingerprint
from measured_exec import execute_measured

CONTEXT = contextvars.ContextVar("pilot_context", default={})
EVENTS = []
OUTPUT = None
CONFIG = {}
CONTAINERS = set()
SNAPSHOTS = {}


def emit(event, **fields):
    row = dict(event=event, timestamp_ns=time.time_ns())
    row.update(CONTEXT.get())
    row.update(fields)
    # Called on the event-loop thread, not concurrently by subprocess workers.
    EVENTS.append(row)
    with (OUTPUT / "events.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


async def pm(*args, **kw):
    return await asyncio.to_thread(podman, *args, **kw)


class Command(ToolCall):
    def __init__(self, command, mutates=True):
        self.command, self.mutates = command, mutates

    def to_dict(self):
        return dict(tool="bash", command=self.command, mutates=self.mutates)

    def will_mutate_state(self):
        return self.mutates


class LoggedClient(TVCacheClient):
    async def find(self, task_id, path):
        t = time.perf_counter()
        r = await super().find(task_id, path)
        emit(
            "cache_lookup",
            task_id=task_id,
            path_hash=sha(json.dumps(path)),
            depth=len(path),
            hit=r.value is not None,
            snapshot_id=r.sandbox_id,
            matched_depth=len(r.sandbox_path or []),
            lookup_ms=(time.perf_counter() - t) * 1000,
        )
        return r

    async def insert(self, *args, **kwargs):
        r = await super().insert(*args, **kwargs)
        emit(
            "cache_insert",
            task_id=args[0],
            depth=len(args[1]),
            snapshot_id=args[3],
            value_inserted=r.value_inserted,
            sandbox_inserted=r.sandbox_inserted,
        )
        return r

    async def unref_sandbox(self, task_id, sandbox_id):
        r = await super().unref_sandbox(task_id, sandbox_id)
        emit("snapshot_unref", task_id=task_id, snapshot_id=sandbox_id, remaining=r)
        return r


class PodmanFilesystemSandbox(Sandbox):
    """Immutable imported-image handles; new isolated container on each restore.

    Commands run in fresh bash shells with fixed /app cwd. No process, socket,
    mount, or persistent shell-state support. Never used with background tasks.
    """

    async def start(self):
        handle = self.env_id
        cfg = CONFIG[self.task_name]
        meta = SNAPSHOTS[handle] if handle else None
        image = meta["image"] if meta else cfg["image"]
        name = "tvcache-live-cpu-" + uuid.uuid4().hex
        CONTAINERS.add(name)
        emit("resource_registered", kind="container", name=name)
        env = (
            meta["env"]
            if meta
            else {
                "TEST_DIR": "/tests",
                "PILOT_TASK": self.task_name,
                **cfg.get("env", {}),
            }
        )
        args = []
        for k, v in sorted(env.items()):
            args += ["--env", k + "=" + v]
        t = time.perf_counter()
        await pm(
            "run",
            "-d",
            "--name",
            name,
            "--network=none",
            "--workdir=/app",
            *args,
            image,
            "sleep",
            "infinity",
        )
        await pm("exec", name, "true")
        self.env_id = name
        elapsed = (time.perf_counter() - t) * 1000
        if meta:
            fingerprint = await asyncio.to_thread(app_fingerprint, name)
            actual = json.loads(
                (
                    await pm(
                        "exec",
                        name,
                        "python3",
                        "-c",
                        'import os,json;print(json.dumps({"cwd":os.getcwd(),"task":os.environ["PILOT_TASK"]}))',
                    )
                ).stdout
            )
            valid = fingerprint == meta["fingerprint"] and actual == {
                "cwd": "/app",
                "task": self.task_name,
            }
            emit(
                "sandbox_restore",
                snapshot_id=handle,
                container=name,
                restore_ms=elapsed,
                app_files_equal=fingerprint == meta["fingerprint"],
                cwd_env_equal=actual == {"cwd": "/app", "task": self.task_name},
                verified=valid,
            )
            assert valid, "Restored state mismatch"
        else:
            if cfg.get("wheelhouse"):
                await pm("cp", str(cfg["wheelhouse"]), name + ":/opt/pilot-wheelhouse")
            emit(
                "sandbox_start",
                container=name,
                start_ms=elapsed,
                fixture_setup_excluded=True,
            )

    async def fork(self):
        sid = "snapshot-" + uuid.uuid4().hex
        image = "localhost/tvcache-live-cpu-" + uuid.uuid4().hex + ":snapshot"
        fingerprint = await asyncio.to_thread(app_fingerprint, self.env_id)
        env = json.loads(
            (
                await pm(
                    "exec",
                    self.env_id,
                    "python3",
                    "-c",
                    "import os,json;print(json.dumps(dict(os.environ)))",
                )
            ).stdout
        )
        env = {
            k: v for k, v in env.items() if k not in ("HOSTNAME", "SHLVL", "_", "PWD")
        }
        # Register before export so failure cleanup also removes a partially imported image.
        SNAPSHOTS[sid] = dict(
            image=image, env=env, fingerprint=fingerprint, task=self.task_name
        )
        emit("resource_registered", kind="image", name=image)
        with tempfile.TemporaryDirectory(
            dir=OUTPUT, prefix="snapshot-work-"
        ) as directory:
            archive = Path(directory) / "rootfs.tar"
            t = time.perf_counter()
            await pm("export", "--output", str(archive), self.env_id, timeout=300)
            export_ms = (time.perf_counter() - t) * 1000
            logical = archive.stat().st_size
            allocated = archive.stat().st_blocks * 512
            t = time.perf_counter()
            await pm("import", str(archive), image, timeout=300)
            import_ms = (time.perf_counter() - t) * 1000
        meta = SNAPSHOTS[sid]
        meta.update(
            create_ms=export_ms + import_ms,
            archive_bytes=logical,
            archive_allocated_bytes=allocated,
        )
        (OUTPUT / (sid + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
        emit(
            "snapshot_create",
            snapshot_id=sid,
            container=self.env_id,
            image=image,
            create_ms=export_ms + import_ms,
            export_ms=export_ms,
            import_ms=import_ms,
            archive_bytes=logical,
            archive_allocated_bytes=allocated,
            physical_image_bytes=None,
            process_state_preserved=False,
            app_fingerprint_sha256=sha(fingerprint),
        )
        return type(self)(self.task_name, sid)

    async def execute(self, tool_call):
        r = await asyncio.to_thread(
            execute_measured, self.env_id, tool_call.command, 180
        )
        emit("tool_execution", container=self.env_id, command=tool_call.command, **r)
        if r["result"]["exit_code"] != 0:
            raise RuntimeError(
                "Pilot command failed: " + json.dumps(r["result"])[-2500:]
            )
        return json.dumps(r["result"], sort_keys=True)

    async def stop(self):
        if self.env_id in SNAPSHOTS:
            meta = SNAPSHOTS[self.env_id]
            r = await pm("rmi", meta["image"], check=False)
            emit("snapshot_delete", snapshot_id=self.env_id, exit_code=r.returncode)
            if r.returncode == 0:
                SNAPSHOTS.pop(self.env_id)
        elif self.env_id in CONTAINERS:
            r = await pm("rm", "-f", self.env_id, check=False)
            emit("sandbox_delete", container=self.env_id, exit_code=r.returncode)
            if r.returncode == 0:
                CONTAINERS.remove(self.env_id)


def python(code):
    return "python3 -c " + shlex.quote(code)


PIPELINE = r"""
import csv,gzip,sqlite3,json
from pathlib import Path
n=2000000
with gzip.open('/app/input.csv.gz','wt',newline='') as f:
    w=csv.writer(f);w.writerow(['id','group_id','amount'])
    w.writerows((i,i%16,i%1000) for i in range(n))
c=sqlite3.connect('/app/prepared.sqlite')
c.execute('CREATE TABLE records (id INTEGER PRIMARY KEY, group_id INTEGER, amount INTEGER)')
with gzip.open('/app/input.csv.gz','rt',newline='') as f:
    rows=csv.reader(f);next(rows)
    c.executemany('INSERT INTO records VALUES (?,?,?)',rows)
c.execute('CREATE INDEX by_group ON records(group_id)');c.commit()
assert c.execute('SELECT COUNT(*) FROM records').fetchone()[0]==n
c.close();print(json.dumps({'prepared_rows':n},sort_keys=True))
"""
FIX_PREFIX = 'python3 -m pip install --no-index --find-links=/opt/pilot-wheelhouse pandas==2.0.0 pyarrow==14.0.0 > /tmp/pilot-install.log 2>&1 && rm -rf /opt/pilot-wheelhouse && python3 -c \'import pandas,pyarrow,json; print(json.dumps({"pandas":pandas.__version__,"pyarrow":pyarrow.__version__},sort_keys=True))\''


def branch(task, label):
    guard = "from pathlib import Path\nassert not any(Path('/app').glob('branch-*')), 'Sibling branch leaked'\n"
    if task == "fix-pandas-version":
        body = """import pandas as pd,pyarrow,json,io
from src.data_processor import load_and_process_data
x=load_and_process_data(io.StringIO('transaction_id,amount,is_approved,transaction_date,processing_date\\n1,10,true,2023-01-15,2023-01-15\\n'))
assert pd.__version__=='2.0.0' and str(x['is_approved'].dtype)=='bool[pyarrow]'
result={'rows':len(x),'pandas':pd.__version__,'branch':LABEL}
"""
    else:
        body = """import sqlite3,json
c=sqlite3.connect('file:/app/prepared.sqlite?mode=ro',uri=True)
g={'A':0,'B':1,'C':2}[LABEL]
count,total=c.execute('SELECT COUNT(*),SUM(amount) FROM records WHERE group_id=?',(g,)).fetchone()
assert count==125000 and total==sum(i%1000 for i in range(g,2000000,16))
c.close();result={'rows':count,'sum':total,'branch':LABEL}
"""
    return Command(
        python(
            guard
            + "LABEL="
            + repr(label)
            + "\n"
            + body
            + "Path('/app/branch-'+LABEL).write_text(LABEL)\nprint(json.dumps(result,sort_keys=True))"
        )
    )


async def verify_task(env):
    if env.task_name != "fix-pandas-version":
        return
    await pm(
        "cp", str(ROOT / "tb1/tasks/fix-pandas-version/tests"), env.env_id + ":/tests"
    )
    # Same upstream tests and previously validated fixture preparation, no edits.
    command = "rm -rf /app/src && mv /tests/src /app/src && /opt/tbench-verify/bin/python -m pytest /tests/test_outputs.py -rA"
    r = await asyncio.to_thread(execute_measured, env.env_id, command, 180)
    emit("upstream_verifier", container=env.env_id, **r)
    assert r["result"]["exit_code"] == 0, r["result"]


async def rollout(task, label, prefix):
    token = CONTEXT.set(dict(task_id=task, rollout=label, mode="live_cache"))
    try:
        async with TvcacheToolExecutor(PodmanFilesystemSandbox, Command, task) as ex:
            await ex.client.close()
            ex.client = LoggedClient()
            await ex.client.connect()
            first = await ex.lookup_or_execute([prefix])
            if label != "A":
                assert ex.rollout_sandbox is None, (
                    "Prefix hit unexpectedly materialized an environment"
                )
            value = await ex.lookup_or_execute([prefix, branch(task, label)])
            await verify_task(ex.rollout_sandbox)
            emit(
                "rollout_complete",
                calls=ex.total_calls,
                executions=ex.total_executions,
                result=json.loads(value),
            )
            return first, value
    finally:
        CONTEXT.reset(token)


async def prepare_wheels(image):
    directory = OUTPUT / "wheelhouse"
    directory.mkdir()
    name = "tvcache-live-cpu-" + uuid.uuid4().hex
    CONTAINERS.add(name)
    await pm(
        "run", "-d", "--name", name, "--network=slirp4netns", image, "sleep", "infinity"
    )
    # Network download belongs to fixture preparation, never the measured shared prefix.
    r = await asyncio.to_thread(
        execute_measured,
        name,
        "python3 -m pip download --only-binary=:all: --dest /tmp/wheels pandas==2.0.0 pyarrow==14.0.0 numpy==1.21.0 python-dateutil==2.9.0.post0 pytz==2025.2 tzdata==2025.2 six==1.17.0",
        180,
    )
    emit("wheelhouse_preparation", **r)
    assert r["result"]["exit_code"] == 0, r["result"]
    await pm("cp", name + ":/tmp/wheels/.", str(directory))
    r = await pm("rm", "-f", name)
    CONTAINERS.remove(name)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()
    }
    (OUTPUT / "wheelhouse-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return directory


async def main(output):
    global OUTPUT, CONFIG
    assert os.environ.get("SLURM_JOB_ID") and socket.gethostname().startswith("nid"), (
        "CPU compute allocation required"
    )
    assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "No GPUs"
    OUTPUT = output
    OUTPUT.mkdir(parents=True, exist_ok=False)
    CONFIG = {
        "fix-pandas-version": {
            "image": "localhost/tvcache-tb1-fix-pandas-version:p62567313"
        },
        "custom-csv-sqlite-pipeline": {"image": "localhost/tvcache-tb1-hello-world:v1"},
    }
    manifest = dict(
        kind="scripted_live_tvcache_cpu_acceptance",
        gpu_count=0,
        model_loaded=False,
        job_id=os.environ["SLURM_JOB_ID"],
        host=socket.gethostname(),
        snapshot_backend="podman_export_import",
        admission="unmodified tvclient adaptive default; initial fork cost 1s, multiplier 2; correctness pilot, not calibrated optimal admission",
        timing="live requests and real sandbox operations; fixture download/copy and verification separately labeled",
        tasks=CONFIG,
        custom_pipeline_rows=2000000,
        process_state_preserved=False,
        server_source=json.loads(
            (ROOT / "cpu-live-pilot/server-source.json").read_text()
        ),
        scripts_sha256={
            n: hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest()
            for n in ["live_tvcache_cpu.py", "collect.py", "measured_exec.py"]
        },
    )
    results = {}
    failure = None
    try:
        for task, cfg in CONFIG.items():
            cfg["image_id"] = (await asyncio.to_thread(image_metadata, cfg["image"]))[
                "Id"
            ]
        CONFIG["fix-pandas-version"]["wheelhouse"] = await prepare_wheels(
            CONFIG["fix-pandas-version"]["image"]
        )
        (OUTPUT / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str) + "\n"
        )
        for task in CONFIG:
            prefix = Command(
                FIX_PREFIX if task == "fix-pandas-version" else python(PIPELINE)
            )
            # Independent uncached branch-B baseline, not a seeded cache entry.
            token = CONTEXT.set(
                dict(task_id=task, rollout="baseline-B", mode="no_cache")
            )
            env = PodmanFilesystemSandbox(task)
            try:
                await env.start()
                baseline_prefix = await env.execute(prefix)
                baseline = await env.execute(branch(task, "B"))
                await verify_task(env)
            finally:
                await env.stop()
                CONTEXT.reset(token)
            a = await rollout(task, "A", prefix)
            # Snapshot must have been admitted naturally before attempting reuse.
            assert any(
                e["event"] == "snapshot_create"
                and e.get("task_id") == task
                and e.get("rollout") == "A"
                for e in EVENTS
            ), "No snapshot admitted; do not claim restore coverage"
            b, c = await asyncio.gather(
                rollout(task, "B", prefix), rollout(task, "C", prefix)
            )
            checks = dict(
                prefix_outputs_equal=a[0] == b[0] == c[0] == baseline_prefix,
                restored_B_matches_uncached_B=b[1] == baseline,
                restored_branches=sum(
                    e["event"] == "sandbox_restore"
                    and e.get("task_id") == task
                    and e.get("verified")
                    for e in EVENTS
                ),
                prefix_executions_in_cached_rollouts=sum(
                    e["event"] == "tool_execution"
                    and e.get("task_id") == task
                    and e.get("mode") == "live_cache"
                    and e["command"] == prefix.command
                    for e in EVENTS
                ),
            )
            assert (
                checks["prefix_outputs_equal"]
                and checks["restored_B_matches_uncached_B"]
                and checks["restored_branches"] == 2
                and checks["prefix_executions_in_cached_rollouts"] == 1
            ), checks
            results[task] = checks
            emit("task_acceptance", task_id=task, **checks)
        async with TVCacheClient() as client:
            dump = await client.dump_all()
            (OUTPUT / "server-dump.json").write_text(json.dumps(dump, indent=2) + "\n")
    except Exception as exc:
        failure = repr(exc)
        emit("pilot_failure", error=failure)
    finally:
        # The server is dedicated to this pilot and is stopped by the job wrapper.
        # All executor contexts have closed; remove only resources registered here.
        for name in list(CONTAINERS):
            await PodmanFilesystemSandbox("", name).stop()
        for sid in list(SNAPSHOTS):
            await PodmanFilesystemSandbox("", sid).stop()
        summary = dict(
            passed=failure is None and len(results) == 2,
            tasks=results,
            error=failure,
            gpu_count=0,
            snapshots_created=sum(e["event"] == "snapshot_create" for e in EVENTS),
            actual_restores=sum(e["event"] == "sandbox_restore" for e in EVENTS),
            result_hits=sum(e["event"] == "cache_lookup" and e["hit"] for e in EVENTS),
            cleanup_complete=not CONTAINERS and not SNAPSHOTS,
            leftovers=dict(containers=sorted(CONTAINERS), snapshots=sorted(SNAPSHOTS)),
        )
        (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
    if not summary["passed"] or not summary["cleanup_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    asyncio.run(main(a.output))
