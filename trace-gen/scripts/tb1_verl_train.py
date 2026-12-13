"""Native veRL GRPO with trace context and full-weight update evidence."""

import hashlib
import json
import os
from pathlib import Path
import time

import hydra
import ray
import torch
import verl
from verl import DataProto
from verl.trainer.main_ppo import TaskRunner, run_ppo
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopManager,
    AgentLoopWorkerBase,
)
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
from verl.single_controller.base.decorator import register
from verl.single_controller.ray.base import RayWorkerGroup
from verl.workers.fsdp_workers import make_nd_compute_dataproto_dispatch_fn
from verl.trainer.ppo.ray_trainer import Role


class TraceWorker(AgentLoopWorkerBase):
    async def _run_agent_loop(self, sampling_params, trajectory, **kwargs):
        return await super()._run_agent_loop(
            sampling_params, trajectory, _trace_context=trajectory, **kwargs
        )


class TraceManager(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        from tb1_verl_server import CappedReplica

        self.rollout_replica_class = CappedReplica
        self.agent_loop_workers_class = ray.remote(TraceWorker)
        super().__init__(*args, **kwargs)


def sample_weights(module):
    values = []
    total = trainable = 0
    for name, p in module.named_parameters():
        assert "lora" not in name.lower()
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
        if p.numel():
            flat = p.detach().reshape(-1)
            n = min(128, p.numel())
            # Integer arithmetic avoids float32 rounding beyond large tensors.
            idx = torch.tensor(
                [i * (p.numel() - 1) // max(1, n - 1) for i in range(n)],
                device=p.device,
                dtype=torch.long,
            )
            values.append(flat[idx].float().cpu())
    assert trainable == total and total > 0, "Expected full-weight trainable model"
    return torch.cat(values), total


class FullWeightWorker(AsyncActorRolloutRefWorker):
    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data):
        self._trace_update_attempt = getattr(self, "_trace_update_attempt", 0) + 1
        attempt = self._trace_update_attempt
        run = Path(os.environ["TB1_FULL_RUN"])
        version = json.loads((run / "policy-state.json").read_text())["policy_version"]
        signal = torch.tensor(
            float(data.batch["advantages"].abs().max()), device="cuda"
        )
        torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX)
        if signal.item() == 0:
            if os.environ.get("TB1_SKIP_ZERO_ADVANTAGE") == "1":
                record = dict(
                    timestamp_ns=time.time_ns(),
                    rank=torch.distributed.get_rank(),
                    training_step=attempt,
                    policy_version=version,
                    reason="zero_advantages",
                    optimizer_step=False,
                )
                with (run / f"update-skips-rank{record['rank']}.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                return DataProto(meta_info={"metrics": {"actor/update_skipped": 1.0}})
            raise RuntimeError(
                "No reward variation; stop canary before uninformative update"
            )
        before, count = sample_weights(self.actor_module_fsdp)
        result = super().update_actor(data)
        after, _ = sample_weights(self.actor_module_fsdp)
        delta = float((after - before).norm())
        record = dict(
            timestamp_ns=time.time_ns(),
            rank=torch.distributed.get_rank(),
            training_step=attempt,
            policy_version_before=version,
            policy_version_after=version + 1,
            trainable_parameters_in_local_shard=count,
            sampled_weight_delta_l2=delta,
            before_sha256=hashlib.sha256(before.numpy().tobytes()).hexdigest(),
            after_sha256=hashlib.sha256(after.numpy().tobytes()).hexdigest(),
            metrics=result.meta_info["metrics"],
        )
        path = (
            Path(os.environ["TB1_FULL_RUN"])
            / f"weight-updates-rank{record['rank']}.jsonl"
        )
        with path.open("a") as f:
            f.write(json.dumps(record, default=float) + "\n")
        assert delta > 0, "No change detected in sampled base-model weights"
        if record["rank"] == 0:
            pending = run / "policy-state.tmp"
            pending.write_text(
                json.dumps(dict(policy_version=version + 1, training_step=attempt))
                + "\n"
            )
            pending.replace(run / "policy-state.json")
        torch.distributed.barrier()
        return result


class TraceTaskRunner(TaskRunner):
    def run(self, config):
        import verl.experimental.agent_loop

        verl.experimental.agent_loop.AgentLoopManager = TraceManager
        assert config.actor_rollout_ref.model.lora_rank == 0
        prepared = json.loads(
            (Path(os.environ["TB1_FULL_RUN"]) / "prepared.json").read_text()
        )
        assert config.data.train_batch_size == len(prepared)  # one full batch per epoch
        (Path(os.environ["TB1_FULL_RUN"]) / "policy-state.json").write_text(
            json.dumps({"policy_version": 0, "training_step": 0}) + "\n"
        )
        return super().run(config)

    def add_actor_rollout_worker(self, config):
        assert config.actor_rollout_ref.actor.strategy == "fsdp"
        self.role_worker_mapping[Role.ActorRollout] = ray.remote(FullWeightWorker)
        return FullWeightWorker, RayWorkerGroup


@hydra.main(
    config_path=str(Path(verl.__file__).parent / "trainer/config"),
    config_name="ppo_trainer",
    version_base=None,
)
def main(config):
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(TraceTaskRunner))


if __name__ == "__main__":
    main()
