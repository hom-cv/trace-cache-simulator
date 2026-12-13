"""Inference-only Terminal-Bench pilot; every command executes in an isolated container."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = """You are solving a terminal task in a Linux container.
Respond with exactly one JSON object: {"command": "bash command"} to execute,
or {"edit": {"path": "/app/file.py", "old_text": "exact existing text", "new_text": "replacement text"}},
or {"done": true} when finished. Do not include markdown fences or other text.
Each command starts a NEW bash shell in /app. Files persist, but shell variables
and cd do not persist between calls. Use explicit paths or combine commands.
Commands have a 60-second limit. {network_instruction}
This is a noninteractive shell, not a terminal editor. Do not launch nano or vim.
Inspect the environment, make the requested changes, and check your work.
Read the actual files before editing. Use the edit action to change source files;
it performs a noninteractive Python replacement. old_text must occur exactly once.
Example format only: {"edit":{"path":"/app/example.py","old_text":"label = 'old'","new_text":"label = 'new'"}}.
Do not edit tests. Run the supplied test command after editing, then finish.
You have at most 12 commands and 2048 generated tokens in total."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def run(args, timeout=180, check=True):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"{args[:3]} exited {p.returncode}: {p.stderr[-3000:]}")
    return p


def podman(*args, **kwargs):
    return run(["podman-hpc", *args], **kwargs)


def parse_action(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    if value.get("done") is True and set(value) == {"done"}:
        return None
    if set(value) == {"edit"}:
        edit = value["edit"]
        if not isinstance(edit, dict) or set(edit) != {"path", "old_text", "new_text"}:
            raise ValueError("edit requires path, old_text, new_text")
        if not all(isinstance(v, str) for v in edit.values()) or not edit["old_text"]:
            raise ValueError("edit values must be strings and old_text nonempty")
        path = Path(edit["path"])
        if (
            not path.is_absolute()
            or ".." in path.parts
            or not str(path).startswith("/app/")
        ):
            raise ValueError("Edit path must be inside /app")
        if path.name.startswith("test") or "tests" in path.parts:
            raise ValueError("Edit source files, not tests")
        code = (
            "import json; from pathlib import Path; "
            + "e=json.loads("
            + repr(canonical(edit))
            + "); "
            + "p=Path(e['path']); "
            + "assert p.resolve().is_relative_to(Path('/app')), 'Path escapes /app'; "
            + "s=p.read_text(); "
            + "assert s.count(e['old_text']) == 1, 'old_text must match exactly once'; "
            + "p.write_text(s.replace(e['old_text'],e['new_text'],1)); print('Edit applied')"
        )
        return "python3 -c " + shlex.quote(code)
    if (
        set(value) != {"command"}
        or not isinstance(value["command"], str)
        or not value["command"].strip()
    ):
        raise ValueError("Expected command string or done=true")
    return value["command"]


class Writer:
    def __init__(self, path, run_id):
        self.path, self.run_id, self.seq = path, run_id, 0

    def emit(self, event, **fields):
        self.seq += 1
        record = dict(
            schema_version=1,
            run_id=self.run_id,
            event_id=self.seq,
            event=event,
            timestamp_ns=time.time_ns(),
            **fields,
        )
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def network_mode():
    mode = os.environ.get("TVCACHE_NETWORK", "slirp4netns")
    if mode not in ("none", "slirp4netns", "host"):
        raise ValueError("TVCACHE_NETWORK must be none, slirp4netns, or host")
    return mode


def start_container(image, name):
    # No host workspace/credential mounts or GPU devices. Network is explicit.
    podman(
        "run",
        "-d",
        "--name",
        name,
        "--network=" + network_mode(),
        "--workdir=/app",
        image,
        "sleep",
        "infinity",
    )


def image_metadata(image):
    # `images` includes migrated images; `inspect` has graph-driver failures for
    # squashed images in Perlmutter's Podman-HPC 1.2.2 installation.
    if ":" not in image.rsplit("/", 1)[-1]:
        image += ":latest"
    rows = json.loads(podman("images", "--no-trunc", "--format=json").stdout)
    matches = [row for row in rows if image in (row.get("Names") or [])]
    if not matches:
        raise RuntimeError(f"Image missing: {image}")
    if len({row["Id"] for row in matches}) != 1:
        raise RuntimeError(f"Ambiguous image tag: {image}")
    return matches[0]


def preflight_images(tasks):
    """Exercise migrated images before loading the GPU model.

    Use image listing for identity and actual execution for capability checks;
    inspect has graph-driver errors with migrated images on a different node.
    """
    identities = {}
    for task in tasks:
        name = "tvcache-preflight-" + uuid.uuid4().hex
        try:
            start_container(f"localhost/tvcache-pilot-{task}:v1", name)
            identities[task] = image_metadata(f"localhost/tvcache-pilot-{task}:v1")
            podman("exec", name, "bash", "-c", "test -d /app && python3 --version")
            for path in ["/pscratch/sd/c/cv272", "/global/homes/c/cv272", "/tests"]:
                if (
                    podman(
                        "exec", name, "test", "!", "-e", path, check=False
                    ).returncode
                    != 0
                ):
                    raise RuntimeError(f"Unexpected host/test path visible: {path}")
        finally:
            podman("rm", "-f", name, check=False)
    return identities


def app_fingerprint(name):
    # Content/path fingerprint for this pilot, not a claim about full process state.
    return podman(
        "exec",
        name,
        "bash",
        "-c",
        "cd /app && find . -type f -print0 | sort -z | xargs -0 -r sha256sum",
    ).stdout


def snapshot_probe(container, writer, identity, prefix_id):
    image = "localhost/tvcache-snapshot-" + uuid.uuid4().hex
    fork = "tvcache-fork-" + uuid.uuid4().hex
    before = app_fingerprint(container)
    try:
        t = time.perf_counter_ns()
        # Podman-HPC 1.2.2 commit fails for these migrated read-only parent images.
        # Explicit alternative: flatten the stopped-at-tool-boundary filesystem.
        # This includes the whole rootfs, not a shared-layer incremental snapshot.
        with tempfile.TemporaryDirectory(prefix="tvcache-snapshot-") as tmp:
            archive = Path(tmp) / "rootfs.tar"
            podman("export", "--output", str(archive), container, timeout=300)
            archive_bytes = archive.stat().st_size
            podman("import", str(archive), image, timeout=300)
        create_ms = (time.perf_counter_ns() - t) / 1e6
        info = image_metadata(image)
        t = time.perf_counter_ns()
        start_container(image, fork)
        podman("exec", fork, "true")
        restore_ms = (time.perf_counter_ns() - t) / 1e6
        restored = app_fingerprint(fork)
        marker = "/app/.snapshot-probe-" + uuid.uuid4().hex
        podman("exec", fork, "bash", "-c", f"printf fork-only > {marker}")
        isolated = (
            podman("exec", container, "test", "!", "-e", marker, check=False).returncode
            == 0
        )
        writer.emit(
            "snapshot_probe",
            **identity,
            prefix_id=prefix_id,
            snapshot_image_id=info["Id"],
            snapshot_create_ms=create_ms,
            snapshot_backend="podman_export_import",
            snapshot_archive_bytes=archive_bytes,
            snapshot_restore_ms=restore_ms,
            image_logical_bytes=info["Size"],
            size_semantics="full logical image size including shared base; not incremental allocation",
            app_files_equal=(before == restored),
            fork_isolated=isolated,
            app_fingerprint_sha256=hashlib.sha256(before.encode()).hexdigest(),
            scope="filesystem /app content; new shell at /app; process state not restored",
        )
        if before != restored or not isolated:
            raise RuntimeError("Snapshot restoration or isolation check failed")
    finally:
        podman("rm", "-f", fork, check=False)
        podman("rmi", image, check=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollouts", type=int, default=2)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--task", choices=["python-mean-fix", "python-csv-summary"])
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.rollouts < 1:
        parser.error("--rollouts must be positive")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Run inside a Slurm compute allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    source = json.loads((ROOT / "tasks/source.json").read_text())
    if args.task:
        source["selected_tasks"] = [args.task]
    print("Checking migrated task images before loading model", flush=True)
    image_identities = preflight_images(source["selected_tasks"])
    import torch
    import transformers
    import yaml

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available")
    source_model_manifest = args.model.parents[1] / "data/sources.json"
    manifest = dict(
        run_id=args.output.name,
        kind="inference_only_pilot",
        cache_mode="off",
        training_steps=0,
        network_mode=network_mode(),
        model_path=str(args.model),
        model_source=json.loads(source_model_manifest.read_text())
        if source_model_manifest.exists()
        else None,
        tasks=source,
        rollouts_per_task=args.rollouts,
        snapshot_probes_enabled=args.snapshot,
        generated_token_budget=args.max_tokens,
        max_calls=12,
        temperature=None if args.greedy else 0.7,
        decoding="greedy" if args.greedy else "sampled",
        action_protocol="bash_or_exact_edit_v2",
        seed_base=5470,
        host=socket.gethostname(),
        slurm_job_id=os.environ["SLURM_JOB_ID"],
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        deviations=[
            "Qwen2.5-Coder-7B reused instead of paper terminal Qwen3-4B",
            "Transformers inference loop; no veRL, GRPO, or weight updates",
            "custom basic Python tasks, not official Terminal-Bench tasks",
            "serial rollouts and fresh shell in /app per command",
            "Podman-HPC; task-configured hidden verifier invoked directly",
            f"container network={network_mode()}; no terminal PTY",
            "snapshot probes use full-rootfs export/import, not Docker commit",
            "snapshot probes outside command timings; no cache reuse",
        ],
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    writer = Writer(args.output / "events.jsonl", args.output.name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model, local_files_only=True
    )
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    summary = []
    system_prompt = SYSTEM.replace(
        "2048 generated", f"{args.max_tokens} generated"
    ).replace(
        "{network_instruction}",
        "External network access is disabled."
        if network_mode() == "none"
        else "External networking is enabled. Python standard-library tasks do not need package installs.",
    )
    for task in source["selected_tasks"]:
        task_dir = ROOT / "tasks" / task
        task_config = yaml.safe_load((task_dir / "task.yaml").read_text())
        instruction = task_config["instruction"]
        verifier_command = task_config.get(
            "verifier_command",
            ["python3", "-m", "pytest", "/tests/test_outputs.py", "-rA"],
        )
        image = f"localhost/tvcache-pilot-{task}:v1"
        image_info = image_identities[task]
        for rollout in range(args.rollouts):
            seed = 5470 + rollout
            transformers.set_seed(seed)
            trajectory = f"{task}-{rollout}"
            identity = dict(
                task_id=task, trajectory_id=trajectory, epoch=None, training_step=None
            )
            container = "tvcache-pilot-" + uuid.uuid4().hex
            root_id = digest([task, source["commit"], image_info["Id"], network_mode()])
            prefix = root_id
            messages = [
                dict(role="system", content=system_prompt),
                dict(role="user", content=instruction),
            ]
            used = calls = 0
            invalid = False
            finish = "turn_limit"
            failed_commands = set()
            rejected_commands = set()
            writer.emit(
                "trajectory_start",
                **identity,
                seed=seed,
                root_id=root_id,
                image_id=image_info["Id"],
                instruction=instruction,
                system_prompt=system_prompt,
            )
            print(f"Starting {trajectory}", flush=True)
            try:
                start_container(image, container)
                for turn in range(12):
                    if used >= args.max_tokens:
                        finish = "token_limit"
                        break
                    prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
                    if inputs.input_ids.shape[1] > 14000:
                        finish = "context_limit"
                        break
                    torch.cuda.synchronize()
                    t = time.perf_counter_ns()
                    with torch.inference_mode():
                        output = model.generate(
                            **inputs,
                            max_new_tokens=min(512, args.max_tokens - used),
                            **(
                                {"do_sample": False}
                                if args.greedy
                                else {
                                    "do_sample": True,
                                    "temperature": 0.7,
                                    "top_p": 0.95,
                                }
                            ),
                            pad_token_id=tokenizer.eos_token_id,
                        )
                    torch.cuda.synchronize()
                    inference_ms = (time.perf_counter_ns() - t) / 1e6
                    tokens = output[0, inputs.input_ids.shape[1] :]
                    used += len(tokens)
                    response = tokenizer.decode(tokens, skip_special_tokens=True)
                    writer.emit(
                        "assistant",
                        **identity,
                        turn=turn,
                        text=response,
                        generated_tokens=len(tokens),
                        inference_ms=inference_ms,
                    )
                    messages.append(dict(role="assistant", content=response))
                    try:
                        command = parse_action(response)
                    except (ValueError, json.JSONDecodeError) as e:
                        invalid = True
                        writer.emit("format_error", **identity, turn=turn, error=str(e))
                        messages.append(
                            dict(
                                role="user",
                                content="Invalid action. Use command, edit with path/old_text/new_text, or done=true.",
                            )
                        )
                        continue
                    if command is None:
                        finish = "done"
                        break
                    if re.match(r"^\s*(nano|vim|vi|emacs)(?:\s|$)", command):
                        writer.emit(
                            "action_rejected",
                            **identity,
                            turn=turn,
                            command=command,
                            reason="Interactive editors unsupported; use edit JSON action",
                        )
                        messages.append(
                            dict(
                                role="user",
                                content='No interactive terminal. Use {"edit":{"path":"/app/file.py","old_text":"exact text","new_text":"replacement"}}.',
                            )
                        )
                        if command in rejected_commands:
                            finish = "stalled"
                            break
                        rejected_commands.add(command)
                        continue
                    if command in failed_commands:
                        writer.emit(
                            "action_rejected",
                            **identity,
                            turn=turn,
                            command=command,
                            reason="Repeated failed command; stopping to limit compute",
                        )
                        finish = "stalled"
                        break
                    parent = prefix
                    key = digest([parent, "bash", command])
                    start_ns = time.time_ns()
                    t = time.perf_counter_ns()
                    p = podman(
                        "exec",
                        container,
                        "timeout",
                        "--signal=TERM",
                        "--kill-after=5s",
                        "60s",
                        "bash",
                        "-c",
                        command,
                        timeout=80,
                        check=False,
                    )
                    elapsed_ms = (time.perf_counter_ns() - t) / 1e6
                    end_ns = time.time_ns()
                    result = dict(
                        stdout=p.stdout, stderr=p.stderr, exit_code=p.returncode
                    )
                    prefix = key  # Conservative: all commands may mutate state.
                    writer.emit(
                        "tool_call",
                        **identity,
                        call_index=calls,
                        turn=turn,
                        tool="bash",
                        arguments={"command": command},
                        state_mutating=True,
                        parent_prefix_id=parent,
                        prefix_id=prefix,
                        cache_key=key,
                        start_ns=start_ns,
                        end_ns=end_ns,
                        execution_ms=elapsed_ms,
                        timing_scope="host podman exec round trip including dispatch",
                        result=result,
                        result_bytes=len(canonical(result).encode()),
                        result_sha256=digest(result),
                        cache_status="off",
                        timed_out=p.returncode in (124, 137),
                        cacheability="not established: state tracked conservatively",
                    )
                    if p.returncode != 0:
                        failed_commands.add(command)
                    else:
                        failed_commands.clear()  # A successful edit may make a previously failing test pass.
                    calls += 1
                    print(
                        f"{trajectory} call={calls} exit={p.returncode} ms={elapsed_ms:.1f}",
                        flush=True,
                    )
                    observation = canonical(result)
                    messages.append(dict(role="user", content=observation[:12000]))
                    if args.snapshot and calls == 1 and p.returncode == 0:
                        snapshot_probe(container, writer, identity, prefix)
                # Keep all hidden tests/solutions outside the agent container until generation is over.
                podman("cp", str(task_dir / "tests"), f"{container}:/tests")
                t = time.perf_counter_ns()
                test = podman(
                    "exec",
                    container,
                    "timeout",
                    "180s",
                    *verifier_command,
                    timeout=200,
                    check=False,
                )
                writer.emit(
                    "verification",
                    **identity,
                    exit_code=test.returncode,
                    stdout=test.stdout,
                    stderr=test.stderr,
                    verification_ms=(time.perf_counter_ns() - t) / 1e6,
                    verifier_command=verifier_command,
                )
                reward = -1 if invalid else int(test.returncode == 0)
                row = dict(
                    **identity,
                    calls=calls,
                    generated_tokens=used,
                    finish_reason=finish,
                    verifier_passed=test.returncode == 0,
                    reward=reward,
                )
                summary.append(row)
                writer.emit("trajectory_end", **row)
                print(json.dumps(row), flush=True)
            except Exception as e:
                writer.emit("infrastructure_error", **identity, error=repr(e))
                raise
            finally:
                podman("rm", "-f", container, check=False)
                (args.output / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n"
                )
    print(f"Completed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
