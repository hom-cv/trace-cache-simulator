# Trace Generation (Perlmutter RL Pipeline)

This folder contains the scripts and configs used to generate the bundled 10-epoch live RL trace (`data/trace/`) and CPU lifecycle calibration (`data/lifecycle-calibration.json`).

**You do not need this folder to run the simulator.** The bundled trace in `data/trace/` replays on any CPU machine with no GPU, model weights, or container runtime.

## Requirements (Perlmutter / Slurm)

Generating a new trace requires a Perlmutter-like Slurm GPU environment with:
- A Slurm GPU allocation (2 GPUs, 64 CPUs; edit account/paths in `scripts/launch-live-10epochs.sh`).
- Staged veRL + vLLM Python runtime (`runtime/verl-spider-fullrl.tar` + `runtime/validated.json`).
- Local `Qwen3-4B-Instruct-2507` weights under `models/Qwen3-4B-Instruct-2507`.
- Built Podman task images and the `tvcache` live-cache server binary (`cpu-live-pilot/target/debug/tvcache`).

## Workflow

1. **Launch 10-epoch GRPO RL with live TVCache recording:**
   ```sh
   bash scripts/launch-live-10epochs.sh
   ```
   This allocates a 2-GPU node and runs `scripts/tb1-full-rl.sh`, which stages the runtime, starts `tvcache --eviction-policy=none`, runs `scripts/tb1_verl_train.py`, and dumps cache state and event logs under `runs/tb1-full-rl-<JOBID>/`.

2. **Export replay files (`requests.jsonl`, `snapshots.jsonl`, `restores.jsonl`, `manifest.json`):**
   ```sh
   python scripts/export_live_replay.py runs/tb1-full-rl-<JOBID>
   ```

3. **Measure CPU container/snapshot lifecycle costs (optional recalibration):**
   ```sh
   python scripts/measure_lifecycle_cpu.py
   ```

4. **Copy into the simulator:**
   Place `events-*.jsonl` (as `events.jsonl`) and the `replay/` directory into `data/trace/`, and the calibration JSON into `data/lifecycle-calibration.json`.
