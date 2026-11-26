# Environment variables

SafeQuant reads its paths from `.env` in the top folder (Python and shell scripts load it
automatically; values already set in the shell win). Start from the template:

```bash
cp .env.example .env
# edit .env (see below)
python -c "import config; print(config.HF_HOME, config.QM_ROOT)"
```

Never share your `.env`: it holds allocation names and personal paths.

## Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `HF_HOME` | yes (cluster) | HuggingFace hub cache |
| `QM_ROOT` | yes (cluster) | Checkpoints: `base/`, `awq/`, `aqlm/`, `gptq/` |
| `REPO_ROOT` | optional | Git checkout (sbatch sets this automatically) |
| `SLURM_ACCOUNT` | Slurm only | Slurm account for `sbatch --account=` |
| `SLURM_PARTITION` | Slurm only | GPU partition (`scripts/submit.sh`) |
| `CONDA_ENV` / `AGENV` | Slurm only | Evaluation / GPTQ build conda environments (`scripts/make_envs.sh`) |
| `AQLM_REPO` | Q-Resafe fold only | Clone of [ISTA-DASLab/AQLM](https://github.com/ISTA-DASLab/AQLM) |

Laptop defaults if unset: `~/.cache/huggingface` and `~/quantized_models`.

Reviewer-run variables (GH200 nodes; all optional):

| Variable | Purpose |
|----------|---------|
| `SQ_GPTQ_DENSE` | `1`: load every GPTQ cell from its dense dequantized copy in `$QM_ROOT/gptq_dense` (docs/MODELS_QUANTIZATION.md); `scripts/_env.sh` sets it when that folder exists |
| `SQ_GPTQ3_DENSE` | `1`: dense copy for GPTQ-3 only |
| `SQ_FIT_JOBS` | Parallel probe fits (X2 diagnostic, X4); default `OMP_NUM_THREADS` or all CPUs |
| `SQ_LOAD_LOCK` | Lock file: processes sharing it load models one at a time (`probe_pool.sbatch` sets it) |
| `SQ_GPUS_PER_NODE` | GPUs per node requested by `scripts/submit.sh` (default 1; 0 = CPU job) |
| `GPTQ_BACKEND` | `autogptq` (default) or `gptqmodel` for `scripts/quantize_gptq.py` |
| `POOL`, `MAX_PAR`, `GPU_BUDGET_GB`, `PROBE_CLAIMS` | `scripts/probe_pool.sbatch`: pieces to run, pieces at once, GPU memory budget, claim folder |
| `EVAL_BATCH_SIZE` | Generation batch size (default 16) |

## Software versions

Earlier run (the two trained-repair tables, LR-QAT and Q-resafe): H100 nodes (loader versions
noted in docs/MODELS_QUANTIZATION.md, e.g. gptqmodel 7.1.0 for GPTQ).

All other reported results (GH200 120GB, aarch64), recorded in every merged result's `piece_env`:

| Package | Version |
|---|---|
| Python | 3.10.22 |
| torch | 2.9.1+cu128 (CUDA 12.8, cuDNN 9.10.2) |
| transformers | 4.57.6 |
| accelerate | 1.10.1 |
| optimum | 2.2.0 |
| aqlm | 1.1.7 |
| bitsandbytes | 0.49.2 |
| tokenizers | 0.22.2 |
| safetensors | 0.6.2 |
| numpy | 2.2.6 |
| triton | 3.5.1 |

GPTQ dense copies were written in a separate env with auto-gptq 0.7.1
(`scripts/make_envs.sh`); gptqmodel 5.7.0 is the GPTQ loader in the main env.

## Local workstation

```bash
# .env
REPO_ROOT=/path/to/safequant
HF_HOME=/data/huggingface
QM_ROOT=/data/quantized_models
```

## Slurm cluster

On a login node, find your Slurm account(s) with the cluster's account tool (often
`accounts`) and the module names with `module avail`, then fill in `.env`:

```bash
# .env
SLURM_ACCOUNT=<your GPU allocation account>
SLURM_PARTITION=<GPU partition>
SLURM_INTERACTIVE_PARTITION=<interactive GPU partition>   # optional: scripts/interactive_queue.sh, probe_interactive_chain.sh
SLURM_CPU_PARTITION=<CPU partition>                       # optional: setup job (downloads) runs here
SLURM_CPU_ACCOUNT=<your CPU allocation account>           # required with SLURM_CPU_PARTITION
HF_HOME=/path/on/project/fs/hf_cache      # large filesystem, not $HOME
QM_ROOT=/path/on/project/fs/quantized_models
CONDA_ENV=/path/to/conda_envs/sq_clean           # created by scripts/make_envs.sh
AGENV=/path/to/conda_envs/sq_autogptq            # GPTQ build env (same script)
CONDA_SH=                        # empty: conda comes from `module load`
MODULES=                         # space-separated modules to load
CUDA_HOME=                       # only exported if set
```

`scripts/_env.sh` (sourced by every job) reads `CONDA_SH`, `MODULES` and `CUDA_HOME` from `.env`.
Submit through `scripts/submit.sh`, which adds the account, partition and GPU request from
`.env` (command-line flags override the `#SBATCH` lines in the job files):

```bash
bash scripts/submit.sh scripts/tests/00_env_check.sbatch
bash scripts/submit.sh scripts/tests/01_smoke_llama_aqlm2.sbatch
```

## Checkpoint layout under `QM_ROOT`

```
quantized_models/
  base/llama7b/
  awq/llama7b/
  aqlm/llama7b/
  gptq/llama7b-gptq4bit-g128/
```
