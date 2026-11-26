# Q-SafeDiag: Auditing Representation, Behavior, and Weight Restoration in Quantized LLMs

Code and result files for a study of how weight-only quantization changes the safety behavior
of instruction-tuned LLMs: what happens to the refusal representation, to behavior on
jailbreak prompts, and how much restoring full-precision weights repairs. Paper-facing code
lives in `core/` and `experiments/`; every result the paper reports is a JSON file under
`outputs/`.

Randomness is pinned to seed **42**.

## Where the reported numbers come from

All reported numbers come from one evaluation per configuration on GH200 GPUs, except LR-QAT,
which comes from an earlier run. The GH200
results are the files tagged `_gh200` (the localization reruns behind Tables 5-7 are tagged
`_flags`); the LR-QAT table reads the files in `outputs/trained_repair/`.
`scripts/result_source.py` holds these rules, and every table script follows them by default.

Q-Resafe is not compared because its released code omits the paper's weight selection.

## Two environments

| Environment | Used for | Versions |
|---|---|---|
| GPTQ build and dequantization | `scripts/quantize_gptq.py`, `scripts/gptq_dequant_dense.py` | transformers 4.44.2, torch 2.7.1, AutoGPTQ 0.7.1 |
| Evaluation | everything else (`core/`, `experiments/`, the table scripts) | transformers 4.57, torch 2.9.1 |

AutoGPTQ 0.7.1 does not run with the newer transformers, so the self-generated GPTQ
checkpoints are built (and, for the dequantization control, dequantized) in their own
environment and then evaluated in the evaluation environment. `scripts/make_envs.sh` creates
both conda environments; `requirements.txt` lists the evaluation packages.
`docs/MODELS_QUANTIZATION.md` gives the GPTQ recipe.

## Regenerate the paper tables (no GPU)

Download and unzip the code, then from its top folder:

```bash
pip install -r requirements.txt                  # or the minimum: numpy pytest and a CPU build of torch
python scripts/paper_values.py --md > PAPER_TABLES.md       # every paper table, from outputs/
python scripts/aggregate_results.py > docs/PAPER_RESULTS.md # per-experiment summary grids
python scripts/reviewer_runs.py                  # additional analyses (docs/REVIEWER_RUNS.md)
python scripts/localization_intervals.py         # rho intervals for Tables 5-7
python scripts/report_all.py                     # consolidated report (scope audit, PPL, screen)
python -m experiments.regime_sweep.paired_screen --variant gh200   # paired McNemar + Holm screen
pytest tests/ -q                                 # regression anchors
```

None of these load a model; they only read `outputs/`. `PAPER_TABLES.md` in the package was
produced by the first command. `python scripts/paper_values.py` without `--md` prints the same
values as JSON, with `meta.files` listing every result file read.

## Prerequisites (to rerun experiments)

- **GPU** with enough memory for 7-8B models (80 GB recommended for the full grid).
- **Python 3.10+** and a CUDA build of PyTorch.
- **Disk:** about 200 GB for the base, AWQ and AQLM checkpoints under `QM_ROOT` (GPTQ adds
  about 20 GB per model and bit width).
- **Hugging Face account** with access to the gated models (Llama, Mistral); run
  `huggingface-cli login` before downloading.

## Setup

### 1. Get the code and install

Download and unzip the code, then from its top folder:

```bash
bash scripts/make_envs.sh          # both conda environments (paths from .env, see below)
# or, evaluation environment only:
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure paths (`.env`)

Copy the template and edit the paths. Python and shell scripts load `.env` from the top
folder automatically. Never share your `.env`.

```bash
cp .env.example .env
```

| Variable | What it is |
|----------|------------|
| `HF_HOME` | Where Hugging Face downloads models (about 200 GB for the paper grid) |
| `QM_ROOT` | Where checkpoints live (`base/`, `awq/`, `aqlm/`, `gptq/` subfolders) |
| `CONDA_ENV` / `AGENV` | Conda environments for evaluation / GPTQ build (created by `scripts/make_envs.sh`) |
| `SLURM_ACCOUNT`, `SLURM_PARTITION` | Slurm only: account and GPU partition (`#SBATCH --account=YOUR_ALLOCATION` is overridden at submit time) |

On a Slurm cluster, check `CUDA_HOME`, `CONDA_SH` and `MODULES` in `.env` against the cluster
(see `docs/ENV.md`).

### 3. Download checkpoints (one-time)

```bash
huggingface-cli login
bash scripts/fetch_checkpoints.sh
```

This fills `$QM_ROOT/base/`, `awq/` and `aqlm/` from Hugging Face. GPTQ checkpoints are
self-generated in the GPTQ environment:

```bash
MODELS=llama7b BITS=4 bash scripts/quantize_gptq_all.sh     # Slurm, one job per model x bits
python scripts/quantize_gptq.py --model llama7b --bits 4     # or directly
```

## Rerun experiments (GPU)

Run one table at a time, or everything. Steps that already have an output JSON under
`outputs/` are skipped.

```bash
python run_pipeline.py --list                  # table -> command map
python run_pipeline.py --table 5 --dry-run     # print the commands for a table
python run_pipeline.py --table 5 --run         # run locally (needs a GPU)
python run_pipeline.py --all --sbatch          # emit sbatch submits for a Slurm cluster
```

A single experiment:

```bash
python -m experiments.headline.headline_eval --model llama7b --quantizer aqlm2
```

Model aliases (for example `llama7b`, `phi3`) and checkpoint paths are in `config.py`.

### On a Slurm cluster

Submit from the top folder so log paths resolve; `scripts/submit.sh` adds the account,
partition and GPU request from `.env`:

```bash
bash scripts/submit.sh scripts/headline/headline_eval_llama.sbatch
```

`scripts/queue.sh` submits the additional analyses with Slurm dependencies, in this order:

1. `bash scripts/make_envs.sh` (once): both environments; `pip freeze` is saved to `scripts/logs/`.
2. Download job (once, about 200 GB): `bash scripts/submit.sh scripts/tests/setup.sbatch`
   (`bash scripts/queue.sh --dry-run` prints the whole plan without submitting).
3. `bash scripts/queue.sh --gptq-only`: the GPTQ-4 build the GPTQ jobs need.
4. `bash scripts/queue.sh --smoke`: every job at `--n_eval 8 --n_reasoning 8`, outputs suffixed
   `_smoke` (also the real CUDA check, since `make_envs.sh` runs without a GPU).
5. `bash scripts/queue.sh --skip-setup --skip-gptq`: the full queue.

## Layout

```
run_pipeline.py           table -> command map, --run / --sbatch / --results
config.py                 model aliases, HF_HOME, QM_ROOT
core/                     shared library (loading, evaluation, restoration, statistics)
experiments/<claim>/      paper experiments
scripts/                  table scripts, environment and cluster helpers
outputs/<claim>/          result JSONs (_gh200 = GH200 runs; trained_repair/ = earlier run)
tests/                    regression anchors
docs/                     environment, reproduction, seeds, GPTQ recipe, result notes
```
