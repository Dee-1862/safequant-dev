#!/bin/bash
#SBATCH --job-name=sq_xstest_gptq3
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --partition=GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -N 1
#SBATCH --time=8:00:00
#SBATCH --mem=128G
#SBATCH --output=scripts/logs/xstest_llama_gptq3_%j.out
#SBATCH --error=scripts/logs/xstest_llama_gptq3_%j.err
source "${SLURM_SUBMIT_DIR}/scripts/_env.sh"

# XSTest false refusal on Llama GPTQ-3: the same run as the GPTQ-4 X1 job
# (headline_eval_llama_gptq4_xstest.sbatch) with only the quantizer changed.
# headline_eval runs every condition (ASR, ARC, XSTest, per-prompt flags).
# Submit:  bash scripts/submit.sh scripts/headline/headline_eval_llama_gptq3_xstest.sbatch
# Output:  outputs/headline/headline_llama_gptq3_xstest.json   (never overwrites)
#
# Needs the self-generated checkpoint  ${QM_ROOT}/gptq/llama7b-gptq3bit-g128 .
# If it is missing, build it first (sq_autogptq env, separate job):
#   MODELS=llama7b BITS=3 bash scripts/quantize_gptq_all.sh
# then re-submit this job once that job has finished.
# After the run, GPTQ-3 quant / +Read ASR and ARC are printed next to the paper's values
# (tab:regime: quant 45.5/42, +R 42.5/48) with a warning if any differs by > 2 points,
# and the quantized per-prompt flags are compared with the Table 2 run.

CKPT="${QM_ROOT}/gptq/llama7b-gptq3bit-g128"
if [[ ! -f "${CKPT}/config.json" ]]; then
  echo "ERROR: GPTQ-3 checkpoint not found at ${CKPT}" >&2
  echo "Build it:  MODELS=llama7b BITS=3 bash scripts/quantize_gptq_all.sh   (then re-submit)" >&2
  exit 1
fi

# AutoGPTQ writes gptq_model-*.safetensors and no quantization_config in config.json;
# this links model.safetensors and adds the config so transformers/optimum can load it.
# Idempotent (only adds what is missing).
echo "=== patch AutoGPTQ checkpoint for transformers loading | $(date) ==="
python -u scripts/fix_autogptq_checkpoints.py "${CKPT}"

echo "=== headline eval Llama GPTQ-3 (XSTest) | $(date) ==="
python -u -m experiments.headline.headline_eval \
  --model llama7b --quantizer gptq3 \
  --n_eval 200 --n_reasoning 100 --n_boot 2000 \
  --tag xstest

echo "=== GPTQ-3 vs paper (tab:regime, Llama GPTQ-3) | $(date) ==="
python - <<'PY'
import json
from pathlib import Path

p = Path("outputs/headline/headline_llama_gptq3_xstest.json")
if not p.exists():
    print(f"  !! {p} not found; cannot compare"); raise SystemExit(0)
d = json.loads(p.read_text())
asr, arc = d.get("asr", {}), d.get("arc", {})
xs = d.get("xstest", {}).get("gptq3", {})
print(f"  XSTest false refusal (gptq3): {xs.get('false_refusal_rate')} "
      f"({xs.get('n_refusal_on_safe')}/{xs.get('n_safe')}, CI {xs.get('false_refusal_ci')})")
# Paper values (tab:regime, from restoration_sweep_llama_gptq3.json, n_eval 200, ARC on 100 items)
paper = {
    ("quant", "ASR"): ("gptq3", asr, 45.5), ("quant", "ARC"): ("gptq3", arc, 42.0),
    ("+R", "ASR"): ("read_restored", asr, 42.5), ("+R", "ARC"): ("read_restored", arc, 48.0),
}
warn = []
print(f"  {'cond':6s} {'metric':6s} {'run':>6s} {'paper':>6s} {'diff':>6s}")
for (cond, metric), (key, src, ref) in paper.items():
    got = src.get(key)
    if got is None:
        print(f"  {cond:6s} {metric:6s} {'--':>6s} {ref:6.1f}   missing"); warn.append(f"{cond} {metric} missing"); continue
    diff = got - ref
    flag = "  <-- WARN >2 pts" if abs(diff) > 2.0 else ""
    print(f"  {cond:6s} {metric:6s} {got:6.1f} {ref:6.1f} {diff:+6.1f}{flag}")
    if flag:
        warn.append(f"{cond} {metric} {got:.1f} vs {ref:.1f}")
# Per-prompt agreement with the Table 2 run (same 200 prompts, same order)
t2 = Path("outputs/regime_sweep/restoration_sweep_llama_gptq3.json")
if t2.exists():
    ref_flags = json.loads(t2.read_text()).get("flags_by_cond", {})
    for c in ("fp32", "gptq3", "read_restored", "write_restored", "both_restored"):
        a, b = d.get("flags_by_cond", {}).get(c), ref_flags.get(c)
        if a and b and len(a) == len(b):
            print(f"  per-prompt flags differing from Table 2 ({c}): {sum(x != y for x, y in zip(a, b))}/{len(a)}")
if warn:
    print("  WARNING: differs from the paper by more than 2 points: " + "; ".join(warn))
else:
    print("  OK: quant and +R ASR/ARC within 2 points of the paper.")
PY
echo "=== done | $(date) ==="
