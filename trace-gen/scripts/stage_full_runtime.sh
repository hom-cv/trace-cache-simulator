#!/usr/bin/env bash
# Source only inside an allocation on a compute node.
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]] && [[ $(hostname) == nid* ]] || return 1
export TB1_LOCAL_ROOT="/tmp/tb1-${SLURM_JOB_ID}"
mkdir -m 700 "$TB1_LOCAL_ROOT"
runtime="$TB1_LOCAL_ROOT/env"
mkdir "$runtime"
stage_started=$(date +%s)
(cd runtime && sha256sum -c verl-spider-fullrl.tar.sha256)
tar -xf runtime/verl-spider-fullrl.tar -C "$runtime"
"$runtime/bin/python" "$runtime/bin/conda-unpack"
export PATH="$runtime/bin:$PATH" CONDA_PREFIX="$runtime" PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/scripts"
unset PYTHONHOME
export HF_HOME="$TB1_LOCAL_ROOT/hf" HF_DATASETS_CACHE="$TB1_LOCAL_ROOT/datasets"
export TRITON_CACHE_DIR="$TB1_LOCAL_ROOT/triton" TORCH_EXTENSIONS_DIR="$TB1_LOCAL_ROOT/torch-extensions"
export TORCHINDUCTOR_CACHE_DIR="$TB1_LOCAL_ROOT/inductor" VLLM_CACHE_ROOT="$TB1_LOCAL_ROOT/vllm"
export TB1_STAGE_SECONDS=$(( $(date +%s) - stage_started ))
echo "Runtime staged locally in $TB1_STAGE_SECONDS seconds: $runtime"
