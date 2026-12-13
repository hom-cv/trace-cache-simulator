"""Pinned upstream TB1 tasks; batched inference overlaps isolated tool calls."""

import argparse
import hashlib
import json
import os
import re
import shlex
import socket
import time
import uuid
import signal
import sys
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collect import (
    ROOT,
    Writer,
    canonical,
    digest,
    network_mode,
    podman,
    image_metadata,
)
from measured_exec import execute_measured
from parallel import Model, execute
from validate_trace import validate

DEADLINE = float("inf")
SYSTEM = """Solve the requested task in a Linux container. Each action starts a fresh noninteractive bash shell in {workdir}, with pipefail enabled: a failed pipeline stage makes the pipeline fail. Files persist; cd and shell variables do not persist between actions. Networking is enabled. Commands time out after 45 seconds.
Respond with exactly ONE bash code block to execute, or the single word DONE when finished. No JSON or explanations.
Example:
```bash
ls -la
```
For multiline files, use a quoted heredoc (no JSON escaping):
```bash
cat > /app/example.py <<'PYCODE'
print("hello")
PYCODE
python3 /app/example.py
```
Inspect existing files before changing them. Keep each action short and complete. Check command errors and verify your work before DONE. Do not repeat an unchanged failing command. Use installed tools; if dependencies are needed, inspect the environment and use a virtual environment for Python packages. Do not use interactive editors. Hidden verifier tests are unavailable. You have at most 16 turns and 2048 generated tokens."""


def start_container(image, name):
    start_ns, timer = time.time_ns(), time.perf_counter_ns()
    podman(
        "run",
        "-d",
        "--name",
        name,
        "--network=" + network_mode(),
        "-e",
        "TEST_DIR=/tests",
        image,
        "sleep",
        "infinity",
    )
    podman("exec", name, "true")
    return dict(
        start_ns=start_ns,
        end_ns=time.time_ns(),
        wall_ms=(time.perf_counter_ns() - timer) / 1e6,
    )


def parse_action(text):
    text = text.strip()
    if text == "DONE":
        return None, ""
    if text.startswith(("```bash", "```sh")):
        match = re.fullmatch(r"```(?:bash|sh)\s*\n(.*?)\n```", text, re.S)
        if not match or not match[1].strip() or re.search(r"^```", match[1], re.M):
            raise ValueError(
                "Return one complete bash block; close the code fence and heredocs"
            )
        return match[1], ""
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value, end = json.JSONDecoder().raw_decode(text)
    ignored = text[end:].strip()
    if not isinstance(value, dict):
        raise ValueError("Expected one JSON object")
    if set(value) == {"done"} and value["done"] is True:
        return None, ignored
    if (
        set(value) == {"command"}
        and isinstance(value["command"], str)
        and value["command"].strip()
    ):
        return value["command"], ignored
    creating = set(value) == {"create"}
    if creating:
        e = value["create"]
        if (
            not isinstance(e, dict)
            or set(e) != {"path", "content"}
            or not all(isinstance(v, str) for v in e.values())
        ):
            raise ValueError("create requires string path and content")
    else:
        if set(value) != {"edit"}:
            raise ValueError("Expected command, create, edit, or done")
        e = value["edit"]
        if (
            not isinstance(e, dict)
            or set(e) != {"path", "old_text", "new_text"}
            or not all(isinstance(v, str) for v in e.values())
        ):
            raise ValueError("edit requires string path, old_text, and new_text")
    path = Path(e["path"])
    if (
        not path.is_absolute()
        or ".." in path.parts
        or str(path).startswith(("/tests/", "/opt/tbench-verify/"))
    ):
        raise ValueError("Use an absolute source-file path")
    code = (
        "import json; from pathlib import Path; e=json.loads("
        + repr(canonical(e))
        + "); p=Path(e['path']); "
    )
    if creating:
        code += "p.parent.mkdir(parents=True,exist_ok=True); f=p.open('x'); f.write(e['content']); f.close(); print('File created')"
    elif not e["old_text"]:
        code += "assert not p.exists() or (p.is_file() and p.stat().st_size==0), 'File is nonempty; use exact edit'; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(e['new_text']); print('Empty/new file populated')"
    else:
        code += "s=p.read_text(); assert s.count(e['old_text'])==1, 'old_text must match exactly once'; p.write_text(s.replace(e['old_text'],e['new_text'],1)); print('Edit applied')"
    return "python3 -c " + shlex.quote(code), ignored


def interactive_editor(command):
    match = re.match(r"^\s*(nano|vim|vi|emacs)(?:\s|$)", command)
    if not match:
        return False
    flags = re.findall(r"(?<!\S)-([a-zA-Z]+)(?=\s|$)", command)
    # Vim Ex+silent scripts are legitimate noninteractive benchmark commands.
    if (
        match.group(1) in ("vim", "vi")
        and any("s" in f for f in flags)
        and any("e" in f.lower() for f in flags)
    ):
        return False
    return True


def run_stage(
    engine,
    output,
    tasks,
    rollouts,
    source,
    images,
    parallelism,
    model_path,
    scripted=False,
    trace_context=None,
):
    output.mkdir(parents=True, exist_ok=False)
    selected = {**source, "selected_tasks": tasks}
    snapshots = output / "runner-sources"
    snapshots.mkdir()
    for name in (
        "tb1_runner.py",
        "parallel.py",
        "collect.py",
        "measured_exec.py",
        "validate_trace.py",
    ):
        shutil.copyfile(ROOT / "scripts" / name, snapshots / name)
    manifest = dict(
        run_id=output.name,
        kind="scripted_harness_test"
        if scripted
        else "terminal_bench_1_inference_traces",
        tasks=selected,
        campaign_id=os.environ.get("TB1_CAMPAIGN"),
        shard_index=int(os.environ.get("TB1_SHARD_INDEX", "0")),
        rollouts_per_task=rollouts,
        parallelism=parallelism,
        model_path=str(model_path),
        network_mode=network_mode(),
        python_executable=sys.executable,
        runtime_prefix=sys.prefix,
        python_version=sys.version,
        training_steps=0,
        cache_mode="off",
        snapshot_probes_enabled=False,
        temperature=None if scripted else 0.4,
        top_p=0.95,
        token_budget=2048,
        max_turns=16,
        max_action_tokens=768,
        independent_token_budgets=True,
        batch_context_policy="cap 4 above 4096 prompt tokens, cap 2 above 6144",
        scheduling="4+4+2 passes; memory-dependent model batch size; model generation overlaps tools",
        max_active_sandboxes=parallelism * 2,
        action_protocol="fenced_bash_tb1_v3",
        shell_options=["pipefail"],
        host=socket.gethostname(),
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_helper_sha256=hashlib.sha256(
            (ROOT / "scripts/parallel.py").read_bytes()
        ).hexdigest(),
        helpers_sha256=hashlib.sha256(
            (ROOT / "scripts/collect.py").read_bytes()
        ).hexdigest(),
        resource_helper_sha256=hashlib.sha256(
            (ROOT / "scripts/measured_exec.py").read_bytes()
        ).hexdigest(),
        resource_instrumentation="fresh in-container Python RUSAGE_CHILDREN wrapper per call",
        timing_note="inference_ms is shared batch latency; do not sum per-trajectory copies",
        seed_note="batch-level RNG seed recorded; batch order affects sampled rollouts",
        deviations=source["deviations"]
        + [
            "no RL updates",
            "no PTY",
            "no snapshot probes during GPU run; snapshot costs unknown until CPU enrichment",
        ],
        image_metadata=images,
    )
    if trace_context:
        manifest.update(kind="terminal_bench_1_rl_traces", **trace_context)
        manifest["deviations"] = [
            d for d in manifest["deviations"] if d != "no RL updates"
        ]
        manifest["temperature"], manifest["top_p"] = 1.0, 1.0
    if not scripted:
        manifest.update(
            torch=engine.torch.__version__,
            transformers=engine.transformers.__version__,
            gpu=engine.torch.cuda.get_device_name(0),
            gpu_total_memory_bytes=engine.torch.cuda.get_device_properties(
                0
            ).total_memory,
            gpu_count=engine.torch.cuda.device_count(),
        )
        provenance = model_path / "source.json"
        if not provenance.exists():
            provenance = model_path.parents[1] / "data/sources.json"
        if provenance.exists():
            manifest["model_source"] = json.loads(provenance.read_text())
    else:
        manifest["gpu_count"] = 0
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    writer = Writer(output / "events.jsonl", output.name)
    summaries = []
    specs = [
        (t, r)
        for first in range(0, rollouts, 4)
        for t in tasks
        for r in range(first, min(first + 4, rollouts))
    ]
    containers = []
    live = []
    pending = {}
    cursor = 0

    def verify(s):
        podman(
            "cp", str(ROOT / "tb1/tasks" / s["task"] / "tests"), s["name"] + ":/tests"
        )
        return execute_measured(
            s["name"],
            shlex.join(s["config"]["verifier_command"]),
            timeout_seconds=min(180, max(60, int(s["config"]["max_test_timeout_sec"]))),
        )

    def cleanup(s):
        start = time.time_ns()
        timer = time.perf_counter_ns()
        p = podman("rm", "-f", s["name"], check=False)
        return dict(
            start_ns=start,
            end_ns=time.time_ns(),
            wall_ms=(time.perf_counter_ns() - timer) / 1e6,
            exit_code=p.returncode,
        )

    with ThreadPoolExecutor(max_workers=parallelism * 2) as pool:

        def submit(kind, s, fn, *args, command=None):
            s["phase"] = kind
            pending[pool.submit(fn, *args)] = (kind, s, command)

        try:
            while live or (cursor < len(specs) and time.monotonic() < DEADLINE):
                for future in [f for f in pending if f.done()]:
                    kind, s, command = pending.pop(future)
                    result = future.result()
                    if kind == "starting":
                        writer.emit(
                            "trajectory_start",
                            **s["identity"],
                            root_id=s["prefix"],
                            image_id=images[s["task"]]["Id"],
                            instruction=s["config"]["instruction"],
                            system_prompt=s["messages"][0]["content"],
                            sandbox_id=s["name"],
                            workdir=images[s["task"]]["workdir"],
                            sandbox_setup=result,
                            scheduled_pass=s["rollout"] // 4,
                            generator="scripted_harness" if scripted else "qwen",
                        )
                        s["phase"] = "ready"
                    elif kind == "tool":
                        data = result["result"]
                        parent = s["prefix"]
                        s["prefix"] = digest([parent, "bash", command])
                        writer.emit(
                            "tool_call",
                            **s["identity"],
                            call_index=s["calls"],
                            turn=s["turn"] - 1,
                            tool="bash",
                            arguments={"command": command},
                            state_mutating=True,
                            parent_prefix_id=parent,
                            prefix_id=s["prefix"],
                            cache_key=s["prefix"],
                            **result,
                            timing_scope="host podman exec including resource wrapper and concurrent contention",
                            result_bytes=len(canonical(data).encode()),
                            result_sha256=digest(data),
                            cache_status="off",
                            timed_out=data["exit_code"] in (124, 137),
                            cacheability="not established; conservative command prefix",
                        )
                        s["calls"] += 1
                        if data["exit_code"]:
                            s["failed"].add(command)
                        else:
                            s["failed"].clear()
                        s["messages"].append(
                            dict(role="user", content=canonical(data)[:10000])
                        )
                        s["phase"] = "ready"
                    elif kind == "verifying":
                        data = result["result"]
                        writer.emit(
                            "verification",
                            **s["identity"],
                            **data,
                            verification_ms=result["execution_ms"],
                            start_ns=result["start_ns"],
                            end_ns=result["end_ns"],
                        )
                        row = dict(
                            **s["identity"],
                            calls=s["calls"],
                            generated_tokens=s["used"],
                            finish_reason=s["finish"],
                            verifier_passed=data["exit_code"] == 0,
                            reward=int(data["exit_code"] == 0),
                            verifier_exit_code=data["exit_code"],
                            format_errors=s["format_errors"],
                        )
                        summaries.append(row)
                        writer.emit("trajectory_end", **row)
                        (output / "summary.json").write_text(
                            json.dumps(summaries, indent=2) + "\n"
                        )
                        print(
                            "RESULT", len(summaries), "/", len(specs), row, flush=True
                        )
                        submit("cleanup", s, cleanup, s)
                    elif kind == "cleanup":
                        writer.emit("sandbox_cleanup", **s["identity"], **result)
                        containers.remove(s["name"])
                        live.remove(s)
                while (
                    len(live) < parallelism * 2
                    and cursor < len(specs)
                    and time.monotonic() < DEADLINE
                ):
                    task, r = specs[cursor]
                    config = next(t for t in source["tasks"] if t["task_id"] == task)
                    name = "tvcache-tb1-" + uuid.uuid4().hex
                    containers.append(name)
                    s = dict(
                        task=task,
                        rollout=r,
                        name=name,
                        identity=dict(
                            task_id=task,
                            trajectory_id=f"{task}-{r}",
                            epoch=None,
                            training_step=None,
                        ),
                        config=config,
                        prefix=digest(
                            [
                                task,
                                source["commit"],
                                images[task]["Id"],
                                network_mode(),
                                "fenced_bash_tb1_v3",
                                "pipefail",
                            ]
                        ),
                        messages=[
                            dict(
                                role="system",
                                content=SYSTEM.format(workdir=images[task]["workdir"]),
                            ),
                            dict(role="user", content=config["instruction"]),
                        ],
                        calls=0,
                        turn=0,
                        used=0,
                        budget=2048,
                        finish=None,
                        failed=set(),
                        rejected=set(),
                        format_errors=0,
                        last_batch=0,
                        spec_index=cursor,
                    )
                    if trace_context:
                        s["identity"].update(
                            epoch=trace_context["epoch"],
                            training_step=trace_context["training_steps"],
                            policy_sha256=trace_context["policy_sha256"],
                            phase=trace_context["phase"],
                        )
                        s["identity"]["trajectory_id"] = (
                            output.name + ":" + s["identity"]["trajectory_id"]
                        )
                    cursor += 1
                    live.append(s)
                    submit(
                        "starting",
                        s,
                        start_container,
                        images[task].get(
                            "image_tag", "localhost/tvcache-tb1-" + task + ":v1"
                        ),
                        name,
                    )
                for s in [s for s in live if s["phase"] == "ready"]:
                    if time.monotonic() >= DEADLINE:
                        s["finish"] = s["finish"] or "allocation_time_budget"
                    elif s["used"] >= s["budget"]:
                        s["finish"] = s["finish"] or "token_limit"
                    elif s["turn"] >= 16:
                        s["finish"] = s["finish"] or "turn_limit"
                    elif not scripted:
                        s["context_tokens"] = len(
                            engine.tokenizer.apply_chat_template(
                                s["messages"], tokenize=True, add_generation_prompt=True
                            )
                        )
                        if s["context_tokens"] > 8192:
                            s["finish"] = "context_limit"
                    if s["finish"]:
                        submit("verifying", s, verify, s)
                ready = sorted(
                    [s for s in live if s["phase"] == "ready"],
                    key=lambda s: (s["last_batch"], s["spec_index"]),
                )[:parallelism]
                if not ready:
                    if pending:
                        wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    continue
                if not scripted:
                    width = max(s["context_tokens"] for s in ready)
                    if width > 6144:
                        ready = ready[:2]
                    elif width > 4096:
                        ready = ready[:4]
                responses, batch = engine.generate(ready)
                batch["trajectories"] = [s["identity"]["trajectory_id"] for s in ready]
                with (output / "batches.jsonl").open("a") as f:
                    f.write(json.dumps(batch) + "\n")
                for s, response in zip(ready, responses):
                    turn = s["turn"]
                    s["turn"] += 1
                    s["used"] += response["generated_tokens"]
                    s["last_batch"] = batch["batch_id"]
                    writer.emit(
                        "assistant",
                        **s["identity"],
                        turn=turn,
                        **response,
                        **{k: v for k, v in batch.items() if k != "trajectories"},
                        timing_scope="shared batch generation",
                    )
                    s["messages"].append(
                        dict(role="assistant", content=response["text"])
                    )
                    try:
                        command, discarded = parse_action(response["text"])
                        if discarded:
                            writer.emit(
                                "action_suffix_ignored",
                                **s["identity"],
                                turn=turn,
                                ignored_text=discarded,
                            )
                            s["messages"].append(
                                dict(
                                    role="user",
                                    content="Only the FIRST JSON action is executed; additional text/actions were ignored. Wait for its result.",
                                )
                            )
                    except ValueError as e:
                        writer.emit(
                            "format_error", **s["identity"], turn=turn, error=str(e)
                        )
                        s["format_errors"] += 1
                        s["messages"].append(
                            dict(
                                role="user",
                                content=f"Invalid action: {e}. Return one complete ```bash code block, or DONE. Do not use JSON.",
                            )
                        )
                        if s["format_errors"] >= 2:
                            s["finish"] = "format_errors"
                        continue
                    if command is None:
                        s["finish"] = "done"
                        continue
                    editor = interactive_editor(command)
                    if editor or command in s["failed"]:
                        writer.emit(
                            "action_rejected",
                            **s["identity"],
                            turn=turn,
                            command=command,
                            reason="Interactive editor"
                            if editor
                            else "Repeated failed command",
                        )
                        s["messages"].append(
                            dict(
                                role="user",
                                content="Use a noninteractive edit or a different command; that action was rejected.",
                            )
                        )
                        if command in s["rejected"] or command in s["failed"]:
                            s["finish"] = "stalled"
                        s["rejected"].add(command)
                        continue
                    submit("tool", s, execute, s["name"], command, command=command)
                first_ids = {
                    (output.name + ":" if trace_context else "") + f"{t}-{r}"
                    for t, r in specs[:4]
                }
                first = [r for r in summaries if r["trajectory_id"] in first_ids]
                if len(first) == min(4, len(specs)) and not any(
                    r["calls"] for r in first
                ):
                    raise RuntimeError(
                        "First group produced no tool calls; stop before further GPU work"
                    )
        except Exception as e:
            writer.emit("infrastructure_error", trajectory_id="runner", error=repr(e))
            raise
        finally:
            # Drain submitted operations before removing their containers.
            for future in pending:
                try:
                    future.result()
                except Exception:
                    pass
            for name in containers:
                podman("rm", "-f", name, check=False)
    if len(summaries) != len(specs):
        report = dict(
            valid=False,
            reason="allocation_time_budget",
            completed=len(summaries),
            requested=len(specs),
        )
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    report = validate(output)
    print(json.dumps(report), flush=True)
    return report


def main():
    global DEADLINE

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Slurm signal " + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        type=Path,
        default=Path(
            "/pscratch/sd/c/cv272/terminal-bench-traces/models/Qwen3-4B-Instruct-2507"
        ),
    )
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--rollouts", type=int, default=10)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    args = p.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and socket.gethostname().startswith("nid")
    source = json.loads((ROOT / "tb1/source.json").read_text())
    prepared = {r["task_id"]: r for r in json.loads(args.prepared.read_text())}
    assert json.loads((args.prepared.parent / "source.json").read_text()) == source, (
        "Task manifest changed after CPU preparation"
    )
    assert args.shards >= 1 and 0 <= args.shard_index < args.shards
    assert args.rollouts > 0
    selected = args.tasks or source["selected_tasks"]
    assert len(selected) == len(set(selected)) and set(selected) <= set(
        source["selected_tasks"]
    )
    tasks = selected[args.shard_index :: args.shards]
    assert tasks
    os.environ["TB1_SHARD_INDEX"] = str(args.shard_index)
    if args.shards > 1:
        args.output = args.output.with_name(
            args.output.name + "-shard-" + str(args.shard_index)
        )
    images = {}
    inventory = json.loads(podman("images", "--no-trunc", "--format=json").stdout)
    for task in tasks:
        row = prepared[task]
        assert row.get("ready"), f"CPU preflight failed: {task}"
        matches = [r for r in inventory if row["image"] in (r.get("Names") or [])]
        assert matches and len({r["Id"] for r in matches}) == 1, (
            "Missing or ambiguous image: " + row["image"]
        )
        image = matches[0]
        assert image["Id"] == row["image_metadata"]["Id"], (
            f"Image changed since CPU validation: {task}"
        )
        images[task] = {**image, "workdir": row["workdir"], "image_tag": row["image"]}
    # Stop new waves early enough for verifier/cleanup; Slurm is the hard 1h cap.
    DEADLINE = time.monotonic() + min(
        52 * 60,
        max(
            0,
            float(os.environ.get("TB1_GPU_DEADLINE_EPOCH", time.time() + 52 * 60))
            - time.time(),
        ),
    )
    print("Validated image identities; loading model", flush=True)
    engine = Model(args.model)
    engine.max_action_tokens = 768
    engine.independent_budgets = True
    batch_size = (
        8
        if engine.torch.cuda.get_device_properties(0).total_memory >= 70 * 1024**3
        else 4
    )
    if args.batch_size is not None:
        assert 1 <= args.batch_size <= batch_size
        batch_size = args.batch_size
    print(
        "Model ready; collecting",
        len(tasks) * args.rollouts,
        "attempts; maximum model batch",
        batch_size,
        flush=True,
    )
    run_stage(
        engine,
        args.output,
        tasks,
        args.rollouts,
        source,
        images,
        batch_size,
        args.model,
    )


if __name__ == "__main__":
    main()
