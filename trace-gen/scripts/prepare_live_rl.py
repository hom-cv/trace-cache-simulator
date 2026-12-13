"""Prepare two controlled-prefix canary tasks; run on CPU before GPU allocation."""

import json
import hashlib
import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from collect import ROOT, image_metadata
from tb1_runner import SYSTEM
from live_tvcache_cpu import PIPELINE

out = ROOT / "data/live-rl-canary"
out.mkdir(parents=True, exist_ok=True)
wheelhouse = ROOT / "runs/live-tvcache-cpu-62738858/pilot/wheelhouse"
assert wheelhouse.exists()
rows = {}
records = []
for task, image in [
    ("fix-pandas-version", "localhost/tvcache-tb1-fix-pandas-version:p62567313"),
    ("custom-csv-sqlite-pipeline", "localhost/tvcache-tb1-hello-world:v1"),
]:
    fixtures = out / task / "public"
    fixtures.mkdir(parents=True, exist_ok=True)
    if task == "fix-pandas-version":
        prepare = "#!/bin/bash\nset -euo pipefail\npython3 -m pip install --no-index --find-links=/opt/pilot-wheelhouse pyarrow==14.0.0 >/tmp/preparation.log 2>&1\npython3 -c 'import pyarrow;print(pyarrow.__version__)'\n"
        source = json.loads((ROOT / "tb1/source.json").read_text())
        config = next(t for t in source["tasks"] if t["task_id"] == task).copy()
        config["instruction"] += (
            "\nControlled-prefix canary: your FIRST tool call must be exactly `bash /opt/pilot/prepare.sh`, alone. This prepares pyarrow but leaves pandas unfixed. Then repair the SYSTEM Python environment (not a virtualenv). Offline wheels for pandas 2.0.0 and dependencies are in /opt/pilot-wheelhouse; pip is configured to use them without networking. Check your repair and finish."
        )
        tests = ROOT / "tb1/tasks/fix-pandas-version/tests"
        live = dict(
            wheelhouse=str(wheelhouse),
            env={"PIP_NO_INDEX": "1", "PIP_FIND_LINKS": "/opt/pilot-wheelhouse"},
            tests_dir=str(tests),
            fixture_dir=str(fixtures),
        )
        commit = source["commit"]
    else:
        prepare = (
            "#!/bin/bash\nset -euo pipefail\nif test -f /app/prepared.sqlite; then echo 'Dataset already prepared'; exit 0; fi\npython3 - <<'PREPARE_PY'\n"
            + PIPELINE
            + "\nPREPARE_PY\n"
        )
        tests = out / task / "tests"
        tests.mkdir(parents=True, exist_ok=True)
        verifier = """import json,math
from pathlib import Path
counts=[0]*16;sums=[0]*16
for i in range(2000000):
 if i%7:counts[i%16]+=1;sums[i%16]+=i%1000
order=sorted(range(16),key=lambda g:(-sums[g],g))[:5]
expected=[dict(group_id=g,count=counts[g],total=sums[g],mean=round(sums[g]/counts[g],6)) for g in order]
actual=json.loads(Path('/app/report.json').read_text())
assert actual==expected,(actual,expected)
print('pipeline report verified')
"""
        (tests / "verify.py").write_text(verifier)
        config = dict(
            task_id=task,
            max_test_timeout_sec=120,
            verifier_command=["python3", "/tests/verify.py"],
            instruction="This is a custom Python/SQLite data-pipeline task. Your FIRST tool call must be exactly `bash /opt/pilot/prepare.sh`, alone. It materializes /app/prepared.sqlite with table records(id INTEGER, group_id INTEGER, amount INTEGER) and an index. Then exclude rows whose id is divisible by 7. For each group compute count, total amount, and mean amount rounded to 6 decimal places. Select the top 5 groups by total descending, breaking ties by group_id ascending. Write /app/report.json as a JSON list in that order, each object containing exactly group_id, count, total, mean. Use Python or SQLite; no networking. Do not modify the input database. Check your output before DONE.",
        )
        live = dict(tests_dir=str(tests), fixture_dir=str(fixtures))
        commit = "custom-pipeline-v1"
    config["required_prefix"] = "bash /opt/pilot/prepare.sh"
    (fixtures / "prepare.sh").write_text(prepare)
    rows[task] = dict(
        image=image,
        image_metadata=image_metadata(image),
        workdir="/app",
        task_config=config,
        source_commit=commit,
        live_cache=live,
        fixture_sha256=hashlib.sha256(prepare.encode()).hexdigest(),
    )
    system = (
        SYSTEM.format(workdir="/app")
        .replace(
            "Networking is enabled.",
            "Networking is disabled; use the supplied offline fixtures.",
        )
        .replace(
            "and use a virtual environment for Python packages.",
            "and follow the task's required Python environment.",
        )
    )
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=config["instruction"]),
    ]
    records.append(
        dict(
            data_source="terminal_canary",
            agent_name="terminal_full_rl",
            prompt=messages,
            ability="terminal",
            reward_model={"style": "rule", "ground_truth": ""},
            extra_info={"task_id": task, "index": len(records)},
        )
    )
tokenizer = AutoTokenizer.from_pretrained(
    str(ROOT / "models/Qwen3-4B-Instruct-2507"), local_files_only=True
)
for record in records:
    n = len(
        tokenizer.apply_chat_template(
            record["prompt"], tokenize=True, add_generation_prompt=True
        )
    )
    assert n <= 1024, n
    print(record["extra_info"]["task_id"], n, "prompt tokens")
pq.write_table(pa.Table.from_pylist(records), out / "tasks.parquet")
(out / "prepared.json").write_text(json.dumps(rows, indent=2) + "\n")
(out / "recipe.json").write_text(
    json.dumps(
        dict(
            kind="controlled_shared_prefix_live_RL",
            task_count=2,
            rollouts_per_task=int(os.environ.get("TB1_ROLLOUTS", "4")),
            evaluation_rollouts_per_task=int(os.environ.get("TB1_EVAL_ROLLOUTS", "2")),
            epochs=int(os.environ.get("TB1_RL_EPOCHS", "1")),
            skip_zero_advantage=os.environ.get("TB1_SKIP_ZERO_ADVANTAGE") == "1",
            required_prefix_contract=True,
            source="explicit preparation instruction; model generates all calls; not natural-prefix benchmark",
        ),
        indent=2,
    )
    + "\n"
)
print("Live RL fixtures prepared")
