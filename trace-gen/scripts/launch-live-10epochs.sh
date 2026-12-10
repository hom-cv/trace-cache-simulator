#!/usr/bin/env bash
set -euo pipefail
cd /pscratch/sd/c/cv272/terminal-bench-traces
export TB1_GPUS=2 TB1_LIVE_CACHE=1 TB1_LIVE_CONCURRENCY=1
export TB1_FULL_DATA="$PWD/data/live-rl-canary" TB1_PROMPT_CAP=1024
export TB1_RL_EPOCHS=10 TB1_ROLLOUTS=4 TB1_EVAL_ROLLOUTS=1
export TB1_SKIP_ZERO_ADVANTAGE=1 TB1_SAVE_FREQ=-1
# salloc releases the allocation as soon as the command returns; Slurm caps it at one hour.
salloc --account=m4999_g --constraint=gpu --qos=shared_interactive --nodes=1 --gpus=2 --cpus-per-task=64 --time=01:00:00 --job-name=tb-live-10ep bash scripts/tb1-full-rl.sh
