"""Terminal environment adapter for veRL's native multi-turn full-weight trainer."""

import asyncio
import json
import os
from pathlib import Path
import shlex
import time
import uuid

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AgentLoopMetrics,
)
from collect import ROOT, canonical, digest, network_mode, podman
from measured_exec import execute_measured
from tb1_runner import SYSTEM, parse_action, interactive_editor, start_container


def emit(event, **fields):
    record = dict(event=event, timestamp_ns=time.time_ns(), **fields)
    path = Path(os.environ["TB1_FULL_RUN"]) / f"events-{os.getpid()}.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


class TerminalAgent(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        if os.environ.get("TB1_LIVE_CACHE") == "1":
            from live_rl_cache import gate

            async with gate():
                return await self._run(sampling_params, **kwargs)
        return await self._run(sampling_params, **kwargs)

    async def _run(self, sampling_params, **kwargs):
        context = kwargs["_trace_context"]
        info = kwargs["extra_info"]
        task = info["task_id"]
        prepared = json.loads(
            (Path(os.environ["TB1_FULL_RUN"]) / "prepared.json").read_text()
        )
        row = prepared[task]
        config = row["task_config"]
        name = "tvcache-fullrl-" + uuid.uuid4().hex
        trajectory = f"step{context['step']}-{'eval' if context['validate'] else 'train'}-{task}-{uuid.uuid4().hex}"
        # Explicit request-local seeds avoid identical streams on identically
        # initialized replicas. Log the base seed so individual turns can replay.
        rollout_seed = int(uuid.uuid4().hex[:15], 16)
        identity = dict(
            task_id=task,
            trajectory_id=trajectory,
            training_step=context["step"],
            epoch=None if context["validate"] else context["step"],
            policy_version=max(0, context["step"] - (0 if context["validate"] else 1)),
            phase="evaluation" if context["validate"] else "training",
        )
        policy_state = Path(os.environ["TB1_FULL_RUN"]) / "policy-state.json"
        if policy_state.exists():
            identity["policy_version"] = json.loads(policy_state.read_text())[
                "policy_version"
            ]
        # One full task batch per epoch: the recipe enforces this mapping.
        prefix = digest(
            [
                task,
                row["source_commit"],
                row["image_metadata"]["Id"],
                network_mode(),
                "fenced_bash_tb1_v3",
                "pipefail",
            ]
        )
        if row.get("live_cache"):
            prefix = digest(
                [
                    prefix,
                    row["fixture_sha256"],
                    row["live_cache"].get("env", {}),
                    "live-filesystem-v1",
                ]
            )
        live = os.environ.get("TB1_LIVE_CACHE") == "1"
        session = None
        system = SYSTEM.format(workdir=row["workdir"])
        if live:
            system = system.replace(
                "Networking is enabled.",
                "Networking is disabled; use the supplied offline fixtures.",
            ).replace(
                "and use a virtual environment for Python packages.",
                "and follow the task's required Python environment.",
            )
        prompt = self.tokenizer.apply_chat_template(
            [
                dict(role="system", content=system),
                dict(role="user", content=config["instruction"]),
            ],
            tokenize=True,
            add_generation_prompt=True,
        )
        assert len(prompt) <= self.config.data.max_prompt_length
        response = []
        mask = []
        calls = 0
        generated = 0
        errors = 0
        finish = "turn_limit"
        failed = set()
        generation_seconds = 0.0
        tool_seconds = 0.0
        max_response = self.config.data.max_response_length
        try:
            if live:
                from live_rl_cache import LiveSession

                session = LiveSession(task, identity)
                await session.start()
                setup = {"mode": "lazy_live_tvcache"}
                name = None
            else:
                setup = await asyncio.to_thread(start_container, row["image"], name)
            emit(
                "trajectory_start",
                **identity,
                root_id=prefix,
                image_id=row["image_metadata"]["Id"],
                sandbox_id=name,
                workdir=row["workdir"],
                sandbox_setup=setup,
                instruction=config["instruction"],
                rollout_seed=rollout_seed,
                sampling_seed_scheme="sha256(base_seed,turn) first 60 bits",
            )
            for turn in range(int(os.environ.get("TB1_MAX_TURNS", "16"))):
                remaining = min(2048 - generated, max_response - len(response))
                if remaining <= 0:
                    finish = "token_limit"
                    break
                params = dict(
                    sampling_params,
                    max_tokens=min(512, remaining),
                    seed=int(digest([rollout_seed, turn])[:15], 16),
                )
                if live:
                    params.update(stop=["\n```"], include_stop_str_in_output=True)
                start = time.time_ns()
                timer = time.perf_counter()
                result = await self.server_manager.generate(
                    request_id=trajectory,
                    prompt_ids=prompt + response,
                    sampling_params=params,
                )
                generation_seconds += time.perf_counter() - timer
                tokens = list(result.token_ids)
                assert len(tokens) <= remaining
                response.extend(tokens)
                mask.extend([1] * len(tokens))
                generated += len(tokens)
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                emit(
                    "assistant",
                    **identity,
                    turn=turn,
                    text=text,
                    generated_tokens=len(tokens),
                    start_ns=start,
                    end_ns=time.time_ns(),
                    sampling_seed=params["seed"],
                )
                observation = None
                try:
                    command, _ = parse_action(text)
                except ValueError as exc:
                    errors += 1
                    emit("format_error", **identity, turn=turn, error=str(exc))
                    observation = (
                        "Invalid action. Return one complete bash code block, or DONE."
                    )
                    if live and calls == 0:
                        observation += " First execute ONLY: " + config.get(
                            "required_prefix", "bash /opt/pilot/prepare.sh"
                        )
                    if errors >= 2:
                        finish = "format_errors"
                        break
                else:
                    if (
                        live
                        and calls == 0
                        and config.get("required_prefix")
                        and command != config["required_prefix"]
                    ):
                        emit(
                            "action_rejected",
                            **identity,
                            turn=turn,
                            command=command,
                            reason="required_prefix_contract",
                        )
                        observation = (
                            "Preparation is required before other actions. Return exactly one bash block containing ONLY this command: "
                            + config["required_prefix"]
                        )
                    elif command is None:
                        finish = "done"
                        break
                    elif interactive_editor(command) or command in failed:
                        finish = "stalled"
                        emit(
                            "action_rejected",
                            **identity,
                            turn=turn,
                            command=command,
                            reason=finish,
                        )
                        break
                    else:
                        timer = time.perf_counter()
                        tool = (
                            await session.request(command)
                            if live
                            else await asyncio.to_thread(
                                execute_measured, name, command
                            )
                        )
                        tool_seconds += time.perf_counter() - timer
                        data = tool["result"]
                        parent = prefix
                        prefix = digest([parent, "bash", command])
                        emit(
                            "tool_call",
                            **identity,
                            call_index=calls,
                            turn=turn,
                            tool="bash",
                            arguments={"command": command},
                            parent_prefix_id=parent,
                            prefix_id=prefix,
                            cache_key=prefix,
                            state_mutating=True,
                            **({"cache_status": "off", **tool}),
                            result_bytes=len(canonical(data).encode()),
                            result_sha256=digest(data),
                            cacheability="not established; conservative command prefix",
                        )
                        calls += 1
                        if data["exit_code"]:
                            failed.add(command)
                        else:
                            failed.clear()
                        observation = canonical(data)[:6000]
                # Qwen ChatML: generated EOS is retained; synthetic delimiters are masked.
                eos = self.tokenizer.eos_token_id
                boundary = [] if response and response[-1] == eos else [eos]
                suffix = self.tokenizer.encode(
                    "\n<|im_start|>user\n"
                    + observation
                    + "<|im_end|>\n<|im_start|>assistant\n",
                    add_special_tokens=False,
                )
                if len(response) + len(boundary) + len(suffix) >= max_response:
                    finish = "context_limit"
                    break
                response.extend(boundary + suffix)
                mask.extend([0] * (len(boundary) + len(suffix)))
            if live:
                verification = await session.request(verify=True)
            else:
                await asyncio.to_thread(
                    podman,
                    "cp",
                    str(ROOT / "tb1/tasks" / task / "tests"),
                    name + ":/tests",
                )
                verification = await asyncio.to_thread(
                    execute_measured,
                    name,
                    shlex.join(config["verifier_command"]),
                    timeout_seconds=min(
                        180, max(60, int(config["max_test_timeout_sec"]))
                    ),
                )
            reward = int(verification["result"]["exit_code"] == 0)
            emit("verification", **identity, **verification)
            emit(
                "trajectory_end",
                **identity,
                calls=calls,
                generated_tokens=generated,
                finish_reason=finish,
                verifier_passed=bool(reward),
                reward=reward,
                format_errors=errors,
                prompt_ids=prompt,
                response_ids=response,
                response_mask=mask,
            )
            assert len(response) == len(mask) and any(mask)
            return AgentLoopOutput(
                prompt_ids=prompt,
                response_ids=response,
                response_mask=mask,
                reward_score=float(reward),
                num_turns=turn + 1,
                metrics=AgentLoopMetrics(
                    generate_sequences=generation_seconds, tool_calls=tool_seconds
                ),
                extra_fields={"trajectory_id": trajectory},
            )
        except BaseException as exc:
            emit("infrastructure_error", **identity, error=repr(exc))
            raise
        finally:
            if session is not None:
                await session.close()
            elif name is not None:
                start = time.time_ns()
                timer = time.perf_counter()
                result = await asyncio.to_thread(podman, "rm", "-f", name, check=False)
                emit(
                    "sandbox_cleanup",
                    **identity,
                    start_ns=start,
                    end_ns=time.time_ns(),
                    wall_ms=(time.perf_counter() - timer) * 1000,
                    exit_code=result.returncode,
                )
