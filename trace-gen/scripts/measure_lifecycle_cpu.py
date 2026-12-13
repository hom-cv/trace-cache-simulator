"""CPU-only lifecycle calibration using actual images and recorded prefix commands."""

import argparse
import json
import time
import uuid
import statistics
import socket
import os
from pathlib import Path
from collect import podman, app_fingerprint, image_metadata

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
assert not os.environ.get("SLURM_JOB_GPUS"), "GPU allocation forbidden"
prepared = json.loads((a.run / "prepared.json").read_text())
requests = [
    json.loads(l) for l in (a.run / "replay/requests.jsonl").read_text().splitlines()
]
snaps = [
    json.loads(l) for l in (a.run / "replay/snapshots.jsonl").read_text().splitlines()
]
containers = set()
images = set()
records = []


def timed(*args):
    t = time.perf_counter()
    podman(*args, timeout=300)
    return (time.perf_counter() - t) * 1000


def emit(r):
    records.append(r)
    with (a.out / "measurements.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)


try:
    for task, cfg in prepared.items():
        candidates = [s for s in snaps if s["task_id"] == task]
        root = min(candidates, key=lambda s: s["prefix_depth"])
        large = max(candidates, key=lambda s: (s["archive_bytes"], s["prefix_depth"]))
        for state, snap in [("preparation", root), ("larger_state", large)]:
            target = next(
                r for r in requests if r["key"] == snap["attached_prefix_key"]
            )
            prefix = sorted(
                [
                    r
                    for r in requests
                    if r["trajectory_id"] == target["trajectory_id"]
                    and r["prefix_depth"] <= target["prefix_depth"]
                ],
                key=lambda r: r["prefix_depth"],
            )
            for repeat in range(3):
                tag = uuid.uuid4().hex
                source = "tvcache-lifecycle-" + tag
                clone = source + "-clone"
                image = "localhost/tvcache-lifecycle-" + tag + ":snapshot"
                archive = a.out / (tag + ".tar")
                env = {
                    "TEST_DIR": "/tests",
                    "PILOT_TASK": task,
                    **cfg["live_cache"].get("env", {}),
                }
                opts = []
                for k, v in sorted(env.items()):
                    opts += ["--env", k + "=" + v]
                containers.add(source)
                t = time.perf_counter()
                podman(
                    "run",
                    "-d",
                    "--name",
                    source,
                    "--network=none",
                    "--workdir=/app",
                    *opts,
                    cfg["image"],
                    "sleep",
                    "infinity",
                )
                podman("exec", source, "true")
                start = (time.perf_counter() - t) * 1000
                t = time.perf_counter()
                if cfg["live_cache"].get("wheelhouse"):
                    podman(
                        "cp",
                        cfg["live_cache"]["wheelhouse"],
                        source + ":/opt/pilot-wheelhouse",
                    )
                podman("cp", cfg["live_cache"]["fixture_dir"], source + ":/opt/pilot")
                fixture = (time.perf_counter() - t) * 1000
                for q in prefix:
                    result = podman(
                        "exec",
                        source,
                        "bash",
                        "-c",
                        q["arguments"]["command"],
                        timeout=180,
                        check=False,
                    )
                    assert result.returncode == q["exit_code"], (
                        "prefix exit differs",
                        task,
                        state,
                        q["prefix_depth"],
                        result.returncode,
                        q["exit_code"],
                    )
                fingerprint = app_fingerprint(source)
                timed("export", "--output", str(archive), source)
                images.add(image)
                timed("import", str(archive), image)
                archive_bytes = archive.stat().st_size
                archive.unlink()
                containers.add(clone)
                restore = timed(
                    "run",
                    "-d",
                    "--name",
                    clone,
                    "--network=none",
                    "--workdir=/app",
                    *opts,
                    image,
                    "sleep",
                    "infinity",
                )
                restore += timed("exec", clone, "true")
                assert app_fingerprint(clone) == fingerprint, (
                    "restored filesystem mismatch"
                )
                assert (
                    podman("exec", clone, "printenv", "PILOT_TASK").stdout.strip()
                    == task
                )
                restored_rm = timed("rm", "-f", clone)
                containers.remove(clone)
                fresh_rm = timed("rm", "-f", source)
                containers.remove(source)
                delete = timed("rmi", image)
                images.remove(image)
                emit(
                    dict(
                        task=task,
                        state=state,
                        repeat=repeat,
                        prefix_key=target["key"],
                        prefix_depth=target["prefix_depth"],
                        archive_bytes=archive_bytes,
                        fresh_start_ms=start,
                        fixture_setup_ms=fixture,
                        restore_start_ms=restore,
                        fresh_teardown_ms=fresh_rm,
                        restored_teardown_ms=restored_rm,
                        snapshot_delete_ms=delete,
                        verified=True,
                    )
                )
    tasks = {}
    for task in prepared:
        rows = [r for r in records if r["task"] == task]
        fields = [
            "fresh_start_ms",
            "fixture_setup_ms",
            "fresh_teardown_ms",
            "restored_teardown_ms",
            "snapshot_delete_ms",
        ]
        tasks[task] = {k: statistics.median(r[k] for r in rows) for k in fields}
        tasks[task]["samples"] = len(rows)
        tasks[task]["ranges_ms"] = {
            k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in fields
        }
    (a.out / "calibration.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                kind="measured CPU lifecycle task medians",
                job_id=os.environ.get("SLURM_JOB_ID"),
                host=socket.gethostname(),
                gpu_count=0,
                tasks=tasks,
                scope="Two recorded states per task, three repetitions each. Actual Podman-HPC run+readiness, fixture cp, rm -f and rmi. Filesystem equality verified before removal. CPU task medians estimate counterfactual costs; no process-memory snapshots.",
            ),
            indent=2,
        )
        + "\n"
    )
finally:
    cleanup = []
    for name in list(containers):
        z = podman("rm", "-f", name, check=False)
        cleanup.append(dict(kind="container", name=name, exit_code=z.returncode))
    for name in list(images):
        z = podman("rmi", name, check=False)
        cleanup.append(dict(kind="image", name=name, exit_code=z.returncode))
    for f in a.out.glob("*.tar"):
        f.unlink()
    (a.out / "cleanup.json").write_text(
        json.dumps(
            dict(
                remaining_resources_cleaned=cleanup,
                passed=all(r["exit_code"] == 0 for r in cleanup),
            ),
            indent=2,
        )
        + "\n"
    )
