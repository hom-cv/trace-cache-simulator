"""Remove only sandbox IDs recorded by this allocation's trace."""

import json
import sys
from pathlib import Path
from collect import podman

for path in Path(sys.argv[1]).glob("events-*.jsonl"):
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        name = row.get("sandbox_id", "")
        if (
            row.get("event") == "trajectory_start"
            and name
            and name.startswith("tvcache-fullrl-")
        ):
            podman("rm", "-f", name, check=False)
