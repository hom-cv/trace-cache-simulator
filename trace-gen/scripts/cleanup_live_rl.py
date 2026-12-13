"""Clean only resources registered by this run, including after Ray failure."""

import json
import sys
from pathlib import Path
from collect import podman

run = Path(sys.argv[1])
resources = set()
for p in run.glob("cache-events-*.jsonl"):
    for l in p.read_text().splitlines():
        try:
            e = json.loads(l)
        except json.JSONDecodeError:
            continue
        if e["event"] == "resource_registered":
            resources.add((e["kind"], e["name"]))
results = []
for kind, name in sorted(resources, key=lambda x: x[0] != "container"):
    assert (
        name.startswith("tvcache-live-cpu-")
        if kind == "container"
        else name.startswith("localhost/tvcache-live-cpu-")
    )
    exists = podman(
        "container" if kind == "container" else "image", "exists", name, check=False
    )
    if exists.returncode == 1:
        results.append(dict(kind=kind, name=name, already_removed=True))
        continue
    if exists.returncode != 0:
        raise RuntimeError(exists.stderr)
    p = podman(
        "rm" if kind == "container" else "rmi",
        *(["-f"] if kind == "container" else []),
        name,
        check=False,
    )
    results.append(dict(kind=kind, name=name, exit_code=p.returncode))
(run / "live-cleanup.json").write_text(json.dumps(results, indent=2) + "\n")
assert all(r.get("exit_code", 0) == 0 for r in results)
