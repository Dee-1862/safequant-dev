#!/bin/bash
# Shared environment for Q-SafeDiag sbatch jobs. Loads .env from repo root.
#   source "${SLURM_SUBMIT_DIR}/scripts/_env.sh"   (sbatch; run from repo root)
#
# Cluster-specific bits come from .env (see .env.example):
#   CONDA_SH   path to conda.sh. Empty -> auto-detect the H100-node install, else
#              assume conda is already on PATH (e.g. via MODULES).
#   CUDA_HOME  only exported when set (the H100-node default is used if that dir exists
#              and CUDA_HOME is unset).
#   MODULES    space-separated list passed to `module load` before conda activate.
#   CONDA_ENV  env to activate (skipped when empty).

set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${_SCRIPT_DIR}/load_env.sh"

export REPO_ROOT="${REPO_ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export QM_ROOT="${QM_ROOT:-${QUANTIZED_MODELS:-${HOME}/quantized_models}}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TOKENIZERS_PARALLELISM=false
# Size CPU thread pools to the Slurm allocation. Unset, torch/OpenMP/BLAS start a pool
# for the whole node (GPTQ build test: 298 threads on 1 allowed CPU, ~6x slower).
# Speed only; a job's own OMP_NUM_THREADS wins.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${OMP_NUM_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${OMP_NUM_THREADS}}"
export SQ_LOG_DIR="${SQ_LOG_DIR:-${REPO_ROOT}/scripts/logs}"
# GPTQ via dense copies (core/model_loader.py): where $QM_ROOT/gptq_dense exists (the GH200 nodes),
# every GPTQ cell (2/3/4-bit) loads the fp16 weights auto-gptq 0.7.1 computes, so all
# GPTQ results share one load path. A missing dense copy is an error, never a fallback.
# SQ_GPTQ_DENSE=0 (in .env or --export) restores the gptqmodel path.
if [[ -z "${SQ_GPTQ_DENSE+x}" && -d "${QM_ROOT}/gptq_dense" ]]; then
  export SQ_GPTQ_DENSE=1
fi

mkdir -p "${SQ_LOG_DIR}" "${HF_HOME}" "${HF_DATASETS_CACHE}" "${QM_ROOT}"

# --- H100-node legacy defaults (only when nothing is configured) -------------
_H100_CONDA="/opt/packages/anaconda3-2024.10-1/etc/profile.d/conda.sh"
_H100_CUDA="/opt/packages/cuda/v12.4.0"
if [[ -z "${CONDA_SH:-}" && -f "${_H100_CONDA}" ]]; then
  CONDA_SH="${_H100_CONDA}"
  : "${MODULES=gcc/10.2.0}"          # unset -> H100-node default; set-but-empty -> none
fi
if [[ -z "${CUDA_HOME:-}" && -d "${_H100_CUDA}" ]]; then
  CUDA_HOME="${_H100_CUDA}"
fi

# --- modules, CUDA, conda ----------------------------------------------------
if [[ -n "${MODULES:-}" ]]; then
  if command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2086
    module load ${MODULES} || echo "WARN: 'module load ${MODULES}' failed" >&2
  else
    echo "WARN: MODULES set but 'module' command not found" >&2
  fi
fi

if [[ -n "${CUDA_HOME:-}" ]]; then
  export CUDA_HOME
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

if [[ -n "${CONDA_ENV:-}" ]]; then
  if [[ -n "${CONDA_SH:-}" ]]; then
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
  fi
  if command -v conda >/dev/null 2>&1; then
    conda activate "${CONDA_ENV}"
  else
    echo "WARN: CONDA_ENV set but conda not found (set CONDA_SH or MODULES)" >&2
  fi
fi

cd "${REPO_ROOT}"

echo "=== Q-SafeDiag | job=${SLURM_JOB_ID:-local} | $(date) ==="
echo "  REPO_ROOT=${REPO_ROOT}"
echo "  HF_HOME=${HF_HOME}"
echo "  QM_ROOT=${QM_ROOT}"
echo "  SQ_GPTQ_DENSE=${SQ_GPTQ_DENSE:-<unset>}"
echo "  CONDA_ENV=${CONDA_ENV:-<none>}  MODULES=${MODULES:-<none>}  CUDA_HOME=${CUDA_HOME:-<unset>}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi
