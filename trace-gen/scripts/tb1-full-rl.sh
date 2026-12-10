#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ $(hostname) != nid* ]]; then
 exec srun --ntasks=1 --gpus-per-task="${TB1_GPUS:-1}" --cpu-bind=none bash scripts/tb1-full-rl.sh
fi
export TB1_FULL_RUN="$PWD/runs/tb1-full-rl-${SLURM_JOB_ID}"
mkdir "$TB1_FULL_RUN"
server_pid=''
cleanup() {
 runtime_exit_status=$?
 trap - EXIT
 if [[ ${TB1_LIVE_CACHE:-0} == 1 && -x ${runtime:-}/bin/python ]]; then
  "$runtime/bin/python" scripts/dump_live_cache.py "$TB1_FULL_RUN" || true
  ray stop --force > "$TB1_FULL_RUN/ray-stop.log" 2>&1 || true
  if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
  "$runtime/bin/python" scripts/cleanup_live_rl.py "$TB1_FULL_RUN" || true
 fi
 if [[ -x ${runtime:-}/bin/python ]]; then
  "$runtime/bin/python" scripts/cleanup_full_rl.py "$TB1_FULL_RUN" || true
 fi
 if [[ ${TB1_LOCAL_ROOT:-} == /tmp/tb1-${SLURM_JOB_ID} ]]; then
  rm -rf -- "$TB1_LOCAL_ROOT"
 fi
 exit "$runtime_exit_status"
}
trap cleanup EXIT
[[ -f runtime/validated.json ]] || { echo 'CPU runtime validation is required'; exit 1; }
/usr/bin/python3 - <<'CHECK_RUNTIME'
import json
from pathlib import Path
assert json.loads(Path('runtime/validated.json').read_text())['archive_sha256'] == Path('runtime/verl-spider-fullrl.tar.sha256').read_text().split()[0], 'Archive has changed since CPU validation'
CHECK_RUNTIME
source scripts/stage_full_runtime.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VLLM_USE_V1=1
full_data="${TB1_FULL_DATA:-$PWD/data/full-rl}"
task_count=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$full_data/prepared.json")
prompt_cap="${TB1_PROMPT_CAP:-512}"
model_len=$((prompt_cap+4096))
if [[ ${TB1_LIVE_CACHE:-0} == 1 ]]; then
 export PYTHONPATH="$PWD/scripts:$PWD/cpu-live-pilot/client"
 python scripts/prepare_live_rl.py
fi
cp "$full_data/prepared.json" "$TB1_FULL_RUN/"
if [[ ${TB1_LIVE_CACHE:-0} == 1 ]]; then
 [[ -f "$full_data/cpu-validation.json" ]] || { echo 'Live agent CPU preflight required'; exit 1; }
 export PYTHONPATH="$PWD/scripts:$PWD/cpu-live-pilot/client" TVCACHE_NETWORK=none
 cp "$full_data/cpu-validation.json" "$full_data/recipe.json" "$TB1_FULL_RUN/"
 cp scripts/live_rl_cache.py scripts/live_tvcache_cpu.py "$TB1_FULL_RUN/"
 cp cpu-live-pilot/server-source.json "$TB1_FULL_RUN/"
 "$PWD/cpu-live-pilot/target/debug/tvcache" --eviction-policy=none > "$TB1_FULL_RUN/cache-server.log" 2>&1 &
 server_pid=$!
 sleep 1
 kill -0 "$server_pid"
fi
cp config/terminal-model.json "$TB1_FULL_RUN/model-source.json"
cp runtime/validated.json runtime/verl-spider-fullrl.tar.sha256 "$TB1_FULL_RUN/"
cp scripts/tb1_verl_agent.py scripts/tb1_verl_train.py scripts/tb1_verl_server.py scripts/tb1-full-rl.sh scripts/stage_full_runtime.sh "$TB1_FULL_RUN/"
python -u scripts/check_staged_runtime.py | tee "$TB1_FULL_RUN/runtime-check.log"
command=(python -u scripts/tb1_verl_train.py)
"${command[@]}" \
 algorithm.adv_estimator=grpo \
 data.train_files="$full_data/tasks.parquet" data.val_files="$full_data/tasks.parquet" \
 data.train_batch_size="$task_count" data.val_batch_size=null data.max_prompt_length="$prompt_cap" data.max_response_length=4096 \
 data.return_raw_chat=True data.filter_overlong_prompts=False data.truncation=error data.shuffle=False \
 actor_rollout_ref.model.path="$PWD/models/Qwen3-4B-Instruct-2507" \
 actor_rollout_ref.model.lora_rank=0 actor_rollout_ref.model.use_remove_padding=False \
 +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
 actor_rollout_ref.model.enable_gradient_checkpointing=True \
 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.optim.weight_decay=0 \
 'actor_rollout_ref.actor.optim.override_optimizer_config={foreach: false}' \
 actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
 actor_rollout_ref.actor.use_torch_compile=False \
 actor_rollout_ref.actor.fsdp_config.param_offload=True \
 actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
 actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.35 actor_rollout_ref.rollout.enforce_eager=True \
 actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.max_model_len="$model_len" \
 actor_rollout_ref.rollout.max_num_batched_tokens="$model_len" actor_rollout_ref.rollout.max_num_seqs=4 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
 actor_rollout_ref.rollout.n="${TB1_ROLLOUTS:-4}" actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
 actor_rollout_ref.rollout.val_kwargs.n="${TB1_EVAL_ROLLOUTS:-2}" actor_rollout_ref.rollout.val_kwargs.do_sample=True \
 actor_rollout_ref.rollout.val_kwargs.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.top_p=1.0 actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
 actor_rollout_ref.rollout.agent.num_workers=1 \
 actor_rollout_ref.rollout.agent.agent_loop_config_path="$PWD/config/terminal-agents.yaml" \
 actor_rollout_ref.rollout.multi_turn.enable=True \
 trainer.logger='[console]' trainer.project_name=terminal-full-rl trainer.experiment_name="canary-${SLURM_JOB_ID}" \
 trainer.nnodes=1 trainer.n_gpus_per_node="${TB1_GPUS:-1}" trainer.val_before_train=False \
 trainer.total_epochs="${TB1_RL_EPOCHS:-3}" trainer.total_training_steps="${TB1_RL_EPOCHS:-3}" trainer.save_freq="${TB1_SAVE_FREQ:-1}" trainer.test_freq=1 \
 trainer.resume_mode=disable trainer.default_local_dir="$TB1_FULL_RUN/checkpoints" \
 trainer.validation_data_dir="$TB1_FULL_RUN/validation" trainer.rollout_data_dir="$TB1_FULL_RUN/rollouts" \
 ray_kwargs.ray_init.num_cpus="$((8*${TB1_GPUS:-1}))" +ray_kwargs.ray_init.include_dashboard=False +ray_kwargs.ray_init._temp_dir="$TB1_LOCAL_ROOT/ray"
