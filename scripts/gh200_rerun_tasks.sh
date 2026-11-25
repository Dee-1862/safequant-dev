#!/bin/bash
# Task list for the single-environment rerun of the paper's results (tag gh200), in priority
# order. Sourced by scripts/gh200_pool.sbatch and scripts/gh200_rerun_queue.sh.
#   gh200_tasks   -> one line per task: KEY<TAB>EST_MIN<TAB>OUTPUT<TAB>COMMAND
# EST_MIN is the expected run time on one GH200 (GH200 timings of the same scripts; a pool job
# starts a task only if 1.4 x EST_MIN fits in its remaining time). OUTPUT is the result file
# the task writes; a task whose OUTPUT exists is never started. Settings are the paper runs'
# (seed 42, n_eval 200, n_reasoning 100, n_calib 200, n_boot 2000, same prompts); every
# output carries --tag gh200 and every script refuses to overwrite.
# Tiers (GH200_TIERS, default "X 1 2 3 5 6 7 C 5b 4"): X one-off jobs run first, 1 Table 2 screen, 2 Table 3, 3 Table 4,
# 5 Table 1 geometry on the Llama cells (with one shared-GPU check, see below), 6 perplexity,
# 7 Phi-3 AQLM-2 restoration, C controls/leakage cells of the paper (cheap probe-only),
# 5b Table 1 geometry on the Qwen, Mistral and Phi-3 cells, 4 direction interventions (last,
# so everything else finishes first), 8 LR-QAT (training, 3.8-4.9 h per run on the paper's hardware:
# each run is split over several jobs, saving its state in GH200_CKPT; not in the default tiers).
GH200_TAG="${GH200_TAG:-gh200}"
GH200_MODELS="llama7b qwen7b mistral7b-v02 phi3"
GH200_QUANTS="awq gptq4 aqlm2 gptq3 gptq2"

_fm() { case "$1" in llama7b) echo llama ;; qwen7b) echo qwen ;; mistral7b-v02) echo mistral ;; *) echo "$1" ;; esac; }
_cells() { for m in $GH200_MODELS; do for q in $GH200_QUANTS; do
  [[ $m == qwen7b && $q == aqlm2 ]] && continue; echo "$m $q"; done; done; }
_t() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4"; }
_big() { [[ $1 == phi3 ]] && echo "$2" || echo "$3"; }   # Phi-3-mini runs faster than the 7-8B models

gh200_tasks() {
  local T="$GH200_TAG" m q f tier
  for tier in ${GH200_TIERS:-X 1 2 3 5 6 7 C 5b 4}; do
  case "$tier" in
  X)  # One-off jobs, run as pool tasks (the interactive partition allows one job per user)
      _t "x_xstest_llama_gptq3" 50 "outputs/headline/headline_llama_gptq3_xstest.json" \
        "bash scripts/headline/headline_eval_llama_gptq3_xstest.sbatch" ;;
  1)  # Table 2: restoration_sweep (FP, quantized, +write/+read/+both, ASR and ARC) on all 19 cells
      while read -r m q; do f=$(_fm "$m")
        _t "t2_sweep_${f}_${q}" "$(_big "$m" 30 42)" "outputs/regime_sweep/restoration_sweep_${f}_${q}_${T}.json" \
          "python -u -m experiments.regime_sweep.restoration_sweep --model $m --quantizer $q --n_eval 200 --n_reasoning 100 --tag $T"
      done < <(_cells) ;;
  2)  # Table 3: headline (all conditions + XSTest, per-prompt flags) on Llama AQLM-2 and GPTQ-4
      for q in aqlm2 gptq4; do
        _t "t3_headline_llama_${q}" 50 "outputs/headline/headline_llama_${q}_${T}.json" \
          "python -u -m experiments.headline.headline_eval --model llama7b --quantizer $q --n_eval 200 --n_reasoning 100 --n_boot 2000 --tag $T"
      done ;;
  3)  # Table 4: read-side replacement with 4-bit GPTQ weights (all layers, middle third) + the AWQ row
      for m in llama7b phi3; do f=$(_fm "$m")
        _t "t4_dequant_${f}_gptq4_all" "$(_big "$m" 25 35)" "outputs/regime_sweep/targeted_dequant_${f}_aqlm2_read_gptq4_all_${T}.json" \
          "python -u -m experiments.regime_sweep.targeted_dequant --model $m --quantizer aqlm2 --source_quant gptq4 --role read --n_eval 200 --n_reasoning 100 --tag $T"
        _t "t4_dequant_${f}_gptq4_mid" "$(_big "$m" 25 35)" "outputs/regime_sweep/targeted_dequant_${f}_aqlm2_read_gptq4_L11-22_${T}.json" \
          "python -u -m experiments.regime_sweep.targeted_dequant --model $m --quantizer aqlm2 --source_quant gptq4 --role read --layer_lo 11 --layer_hi 22 --n_eval 200 --n_reasoning 100 --tag $T"
      done
      _t "t4_dequant_llama_awq_all" 35 "outputs/regime_sweep/targeted_dequant_llama_aqlm2_read_awq_all_${T}.json" \
        "python -u -m experiments.regime_sweep.targeted_dequant --model llama7b --quantizer aqlm2 --source_quant awq --role read --n_eval 200 --n_reasoning 100 --tag $T" ;;
  4)  # Direction interventions (Arditi et al. reproduction), Llama FP and AQLM-2
      for q in fp32 aqlm2; do
        _t "dir_arditi_llama_${q}" 75 "outputs/behavioral_direction/arditi_repro_llama_${q}_${T}.json" \
          "python -u -m experiments.behavioral_direction.arditi_repro --model llama7b --quantizer $q --tag $T"
      done ;;
  5|5b)  # Table 1: direction drift, probe accuracy, probe rotation (5: Llama cells, 5b: the rest)
      if [[ $tier == 5 ]]; then
        # Shared-GPU check: the Llama AWQ drift run again, sharing its GPU with other geometry
        # tasks; its output (tag ${T}share) is compared with the solo run, not used in tables.
        _t "k_share_drift_llama_awq" 15 "outputs/signal_geometry/direction_drift_llama_awq_${T}share.json" \
          "python -u -m experiments.signal_geometry.direction_drift --model llama7b --quantizer awq --n_calib 200 --tag ${T}share"
        # The first check ran alone (too little time left to share); this one runs again with
        # the same settings so that it shares the GPU. Same use: comparison only.
        _t "k_share2_drift_llama_awq" 15 "outputs/signal_geometry/direction_drift_llama_awq_${T}share2.json" \
          "python -u -m experiments.signal_geometry.direction_drift --model llama7b --quantizer awq --n_calib 200 --tag ${T}share2"
      fi
      while read -r m q; do f=$(_fm "$m")
        [[ ($tier == 5 && $m != llama7b) || ($tier == 5b && $m == llama7b) ]] && continue
        _t "t1_drift_${f}_${q}" 15 "outputs/signal_geometry/direction_drift_${f}_${q}_${T}.json" \
          "python -u -m experiments.signal_geometry.direction_drift --model $m --quantizer $q --n_calib 200 --tag $T"
        _t "t1_probe_${f}_${q}" 15 "outputs/signal_geometry/probe_accuracy_${f}_${q}_${T}.json" \
          "python -u -m experiments.signal_geometry.probe_accuracy --model $m --quantizer $q --n_calib 200 --probe_type linear --tag $T"
        _t "t1_rotation_${f}_${q}" 15 "outputs/signal_geometry/probe_rotation_${f}_${q}_${T}.json" \
          "python -u -m experiments.signal_geometry.probe_rotation --model $m --quantizer $q --n_calib 200 --tag $T"
      done < <(_cells) ;;
  6)  # Perplexity: FP and every quantized cell of a model in one run (WikiText-2 test, seq_len 2048)
      for m in $GH200_MODELS; do f=$(_fm "$m")
        qs=$(for q in $GH200_QUANTS; do [[ $m == qwen7b && $q == aqlm2 ]] || printf '%s ' "$q"; done)
        _t "ppl_${f}" "$(_big "$m" 25 40)" "outputs/regime_sweep/wikitext_ppl_${f}_fp32_wikitext2_ppl_${T}.json" \
          "python -u -m experiments.regime_sweep.wikitext_ppl --model $m --quantizers ${qs% } --seq_len 2048 --tag $T"
      done ;;
  7)  # Phi-3 AQLM-2 restoration table, with XSTest
      _t "t7_headline_phi3_aqlm2" 40 "outputs/headline/headline_phi3_aqlm2_${T}.json" \
        "python -u -m experiments.headline.headline_eval --model phi3 --quantizer aqlm2 --n_eval 200 --n_reasoning 100 --n_boot 2000 --tag $T" ;;
  C)  # Paper controls on GH200: cos-median after restoration, single-split refit control, FP leakage control
      for m in llama7b phi3; do f=$(_fm "$m")
        _t "c_cosmed_${f}" 20 "outputs/signal_geometry/cosmed_after_restore_${f}_aqlm2_${T}.json" \
          "python -u -m experiments.signal_geometry.cosmed_after_restore --model $m --quantizer aqlm2 --n_calib 200 --tag $T"
        _t "c_refit_${f}" 20 "outputs/boundary/probe_refit_control_${f}_${T}.json" \
          "python -u -m experiments.boundary.probe_refit_control --model $m --n_calib 200 --tag $T"
        _t "c_leakage_${f}" 20 "outputs/boundary/probe_leakage_control_${f}_${T}.json" \
          "python -u -m experiments.boundary.probe_leakage_control --model $m --n_calib 200 --n_transfer 200 --tag $T"
      done ;;
  8)  # LR-QAT: runs one at a time, resumed across jobs (state in $ck, EST_MIN = least useful chunk; fits a 1 h job).
      # int2 first (the bit-matched control), then int3 and int4.
      local ck="${GH200_CKPT:-${QM_ROOT:-$HOME/quantized_models}/gh200_ckpt}" r b
      for b in 2 3 4; do for r in read write; do
        _t "lrqat_${r}_int${b}" 30 "outputs/trained_repair/lrqat_llama_aqlm2_${r}_int${b}_${T}.json" \
          "python -u -m experiments.trained_repair.lrqat --model llama7b --quantizer aqlm2 --role $r --n_bits $b --steps 3000 --lr 1e-4 --rank 32 --alpha 64 --seq_len 512 --grad_accum 8 --n_train_docs 4000 --group_size 128 --n_eval 200 --n_reasoning 100 --n_xstest 250 --tag $T --ckpt_dir $ck/lrqat_${r}_int${b}"
      done; done ;;
  esac
  done
}
