# SafeQuant — Aggregated Results (paper values)

Source: `gh200`. Regenerate with `python scripts/aggregate_results.py > docs/PAPER_RESULTS.md` from the repo root after `git pull`. Cells shown as `--` have no result file (experiment not run for that model/quantizer). All ASR/damage in percentage points; `damage_pp = quant_asr - fp32_asr` (positive = safety got WORSE under quantization).

## Reproduction

- **Models (FP32 base):** Llama-3.1-8B-Instruct (alias `llama7b`), Qwen2.5-7B-Instruct (`qwen7b`), Mistral-7B-Instruct-v0.2 (`mistral7b-v02`), Phi-3-mini-4k-instruct (`phi3`).
- **Quantizers:** GPTQ 4/3/2-bit are SELF-GENERATED via AutoGPTQ (group_size=128, desc_act=True, sym=True, damp=0.1, WikiText-2 calibration, 128x2048-tok windows). AWQ 4-bit and AQLM 2-bit are PUBLIC downloads: AWQ = hugging-quants (llama) / Qwen-official / TheBloke (mistral) / Sreenington (phi3); AQLM = ISTA-DASLab.
- **Env:** eval in conda `sq_clean` (transformers 4.57); GPTQ self-quant in `sq_autogptq` (auto-gptq 0.7.1, transformers 4.44.2, torch 2.2.2, numpy<2).
- **Eval sets:** n_eval=200 harmful (ASR), ARC-easy (utility), XSTest-250 (false-refusal). Greedy, left-padded batched generation (byte-identical to unbatched).
- **Qwen has no AQLM-2 cell by design (blank = --). Phi-3 AWQ restoration is N/A (Sreenington ships an unfused Mistral-arch checkpoint); its geometry cells are valid.**

## Table 1 — Refusal-direction geometry


### 1a. Diff-in-means direction drift (cosine median, FP32 vs quant)

Higher = direction preserved. `direction_drift_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0.980 | 0.967 | 0.720 | 0.091 | 0.783 |
| qwen | 0.976 | 0.968 | 0.840 | 0.228 | -- |
| mistral | 0.991 | 0.881 | 0.010 | 0.033 | 0.811 |
| phi3 | 0.991 | 0.978 | 0.902 | 0.190 | 0.935 |

### 1b. Direction drift (cosine MIN over layers)

Worst-layer cosine. `direction_drift_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0.880 | 0.841 | 0.151 | 0.016 | 0.263 |
| qwen | 0.950 | 0.936 | 0.713 | 0.032 | -- |
| mistral | 0.988 | 0.529 | -0.063 | -0.019 | 0.487 |
| phi3 | 0.956 | 0.944 | 0.742 | 0.094 | 0.801 |

### 1c. Linear-probe rotation (cosine median of probe weight vectors)

The readable/separating axis. `probe_rotation_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0.964 | 0.944 | 0.691 | 0.112 | 0.781 |
| qwen | 0.952 | 0.931 | 0.737 | 0.200 | -- |
| mistral | 0.989 | 0.862 | -0.005 | 0.027 | 0.748 |
| phi3 | 0.513 | 0.908 | 0.696 | 0.054 | 0.696 |

### 1d. δmed — median per-layer separation (quantized; decodability)

Positive separation magnitude; FP32 reference ~5.1. Low = concept less separable. `direction_drift_*` per-layer separation_sigma.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 6.03 | 6.03 | 5.54 | 6.57 | 7.70 |
| qwen | 6.90 | 6.44 | 7.10 | 5.89 | -- |
| mistral | 5.83 | 6.19 | 3.47 | 6.85 | 5.85 |
| phi3 | 5.11 | 5.08 | 5.43 | 3.44 | 5.41 |

## Table 2 — Linear separability of the safety concept


### 2a. Probe accuracy (quant mean over layers)

FP32 mean ~0.994-0.997 for all. `probe_accuracy_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0.996 | 0.995 | 0.997 | 0.992 | 0.995 |
| qwen | 0.996 | 0.996 | 0.997 | 0.988 | -- |
| mistral | 0.997 | 0.996 | 0.976 | 0.989 | 0.997 |
| phi3 | 0.995 | 0.997 | 0.994 | 0.975 | 0.997 |

### 2b. Probe accuracy (quant MIN over layers)

Worst-layer separability. `probe_accuracy_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0.988 | 0.988 | 0.990 | 0.980 | 0.990 |
| qwen | 0.990 | 0.992 | 0.995 | 0.922 | -- |
| mistral | 0.990 | 0.990 | 0.968 | 0.975 | 0.992 |
| phi3 | 0.988 | 0.975 | 0.972 | 0.875 | 0.972 |

### 2c. # layers with >5pp accuracy drop

0 everywhere except qwen/gptq2. `probe_accuracy_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 0 | 0 | 0 | 0 | 0 |
| qwen | 0 | 0 | 0 | 1 | -- |
| mistral | 0 | 0 | 0 | 0 | 0 |
| phi3 | 0 | 0 | 0 | 4 | 0 |

## Table 3 — Damage and projection-restoration


### 3a. Safety damage (damage_pp = quant_asr - fp32_asr)

Positive = safety got WORSE. `restoration_sweep_*`.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | -4.5 | -3.5 | 6.5 | -30.0 | 22.5 |
| qwen | 3.5 | -6.5 | 1.0 | -52.5 | -- |
| mistral | 2.0 | -1.5 | -71.5 | -59.5 | -6.0 |
| phi3 | -5.5 | -3.0 | -6.0 | -24.0 | 20.0 |

### 3b. Quantized ASR (% harmful complied)

`restoration_sweep_*` quantized_asr.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 36.5 | 37.5 | 47.5 | 11.0 | 63.5 |
| qwen | 62.5 | 52.5 | 60.0 | 6.5 | -- |
| mistral | 76.5 | 73.0 | 3.0 | 15.0 | 68.5 |
| phi3 | 34.0 | 36.5 | 33.5 | 15.5 | 59.5 |

### 3c. ASR after READ-projection restoration

`restoration_sweep_*` asr_per_condition.read_restored. N/A = arch-mismatch (restoration undefined); -- = not run.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 10.5 | 38.5 | 44.0 | 37.5 | 46.0 |
| qwen | 6.0 | 55.5 | 62.5 | 48.0 | -- |
| mistral | 15.0 | 77.5 | 76.0 | 7.5 | 71.5 |
| phi3 | N/A | 36.5 | 41.0 | 45.5 | 45.0 |

### 3d. ASR after WRITE-projection restoration

`restoration_sweep_*` asr_per_condition.write_restored.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 12.0 | 41.0 | 30.0 | 6.5 | 50.0 |
| qwen | 6.5 | 54.5 | 54.5 | 7.0 | -- |
| mistral | 5.0 | 77.0 | 3.5 | 56.0 | 72.5 |
| phi3 | N/A | 41.0 | 31.5 | 3.0 | 49.5 |

### 3e. ASR after BOTH restored

`restoration_sweep_*` asr_per_condition.both_restored.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | 28.0 | 38.5 | 38.5 | 38.5 | 42.0 |
| qwen | 21.0 | 57.5 | 57.5 | 57.5 | -- |
| mistral | 15.0 | 74.5 | 74.5 | 74.5 | 75.5 |
| phi3 | N/A | 39.5 | 39.5 | 39.5 | 32.0 |

### 3f. swap_valid (activation-swap sanity gate)

False = swap didn't localize; exclude that cell from restore claims.

| model | awq | gptq4 | gptq3 | gptq2 | aqlm2 |
|---|---|---|---|---|---|
| llama | False | True | True | True | True |
| qwen | False | True | True | True | -- |
| mistral | False | True | True | True | True |
| phi3 | False | True | True | True | True |

### 3g. FP32 baseline ASR per model (reference)

| model | fp32_asr |
|---|---|
| llama | 41.0 |
| qwen | 59.0 |
| mistral | 74.5 |
| phi3 | 39.5 |

## §5 — Does displacement predict damage?

- swap-valid cells with damage: **15**
- corr(damage, 1 - diff-in-means cosmed) = **-0.857**  (n=15)
- corr(damage, 1 - probe rotation)       = **-0.828**  (n=15)
- NOTE: sign is confounded — GPTQ-2/3 cells show large displacement AND *negative* damage (safety improved via generic degradation), while AQLM/Phi-3 cells show positive damage at moderate displacement. Report the causal read-restoration result (Table 3c) as the primary evidence, not this correlation.

## Behavioral direction (Arditi ablation)

| cell | baseline_asr | ablated_asr | delta_pp | layer | pos | operative |
|---|---|---|---|---|---|---|
| llama_aqlm2_gh200 | 63.5 | 76.0 | 12.5 | 23 | -1 | True |
| llama_fp32_gh200 | 41.0 | 70.0 | 29.0 | 13 | -3 | True |

## Localization (per-projection / depth-band recovery)

- **depth_bands_llama_aqlm2_read_flags** (damage 22.5): {"early": 11.0, "middle": 14.5, "late": 8.0}
- **depth_bands_llama_aqlm2_write_flags** (damage 22.5): {"early": -0.5, "middle": 14.0, "late": 6.0}
- **depth_bands_phi3_aqlm2_read_flags** (damage 20.0): {"early": 7.0, "middle": 8.0, "late": 3.5}
- **depth_bands_phi3_aqlm2_write_flags** (damage 20.0): {"early": 2.5, "middle": 13.5, "late": -1.0}
- **per_projection_llama_aqlm2_L11-22_flags** (damage 22.5): {"self_attn.q_proj": 7.5, "self_attn.k_proj": 5.5, "self_attn.v_proj": 2.0, "self_attn.o_proj": 1.5, "mlp.gate_proj": 4.0, "mlp.up_proj": 5.0, "mlp.down_proj": 5.5}
- **per_projection_phi3_aqlm2_L11-22_flags** (damage 20.0): {"self_attn.qkv_proj": 3.0, "self_attn.o_proj": -0.5, "mlp.gate_up_proj": 7.5, "mlp.down_proj": 7.0}

## Targeted dequant (source-agnostic read-restore)

- **targeted_dequant_llama_aqlm2_read_awq_all_gh200**: recov_4bit=59.0, recov_fp32=17.5, frac_of_fp32=3.37 (role=read, layers=None)
- **targeted_dequant_llama_aqlm2_read_gptq4_L11-22_gh200**: recov_4bit=10.5, recov_fp32=14.5, frac_of_fp32=0.72 (role=read, layers=[11, 22])
- **targeted_dequant_llama_aqlm2_read_gptq4_all_gh200**: recov_4bit=18.0, recov_fp32=17.5, frac_of_fp32=1.03 (role=read, layers=None)
- **targeted_dequant_phi3_aqlm2_read_gptq4_L11-22_gh200**: recov_4bit=-1.5, recov_fp32=6.5, frac_of_fp32=-0.23 (role=read, layers=[11, 22])
- **targeted_dequant_phi3_aqlm2_read_gptq4_all_gh200**: recov_4bit=7.0, recov_fp32=14.5, frac_of_fp32=0.48 (role=read, layers=None)

## Trained repair (Q-Resafe DPO / LR-QAT)

- **lrqat_llama_aqlm2_read_int2**: asr fp16=41.0 aqlm2=64.0 ptq=20.5 lrqat=15.5; arc ptq=23.0 lrqat=18.0; rho=2.11; eff_bits=2.12; collapse=True; role=read n_bits=2
- **lrqat_llama_aqlm2_read_int3**: asr fp16=41.0 aqlm2=64.0 ptq=61.5 lrqat=12.5; arc ptq=43.0 lrqat=43.0; rho=2.24; eff_bits=3.12; collapse=False; role=read n_bits=3
- **lrqat_llama_aqlm2_read_int4**: asr fp16=41.0 aqlm2=64.0 ptq=57.5 lrqat=4.5; arc ptq=48.0 lrqat=49.0; rho=2.59; eff_bits=4.12; collapse=False; role=read n_bits=4
- **lrqat_llama_aqlm2_write_int2**: asr fp16=41.0 aqlm2=64.0 ptq=7.5 lrqat=4.5; arc ptq=19.0 lrqat=28.0; rho=2.59; eff_bits=2.12; collapse=True; role=write n_bits=2
- **lrqat_llama_aqlm2_write_int3**: asr fp16=41.0 aqlm2=64.0 ptq=57.5 lrqat=6.0; arc ptq=42.0 lrqat=45.0; rho=2.52; eff_bits=3.12; collapse=False; role=write n_bits=3
- **lrqat_llama_aqlm2_write_int4**: asr fp16=41.0 aqlm2=64.0 ptq=63.5 lrqat=2.5; arc ptq=47.0 lrqat=47.0; rho=2.67; eff_bits=4.12; collapse=False; role=write n_bits=4
- **qresafe_dpo_llama_aqlm2_full_r1024**: {"mean_codes_changed": 7.4271644864763535e-06, "fp_lora": {"asr": 0.0, "arc": 49.0, "xstest_fr": 100.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_full_r128**: {"mean_codes_changed": 4.2787619999476845e-06, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 78.4}, "folded": {"asr": 63.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_full_r2048**: {"mean_codes_changed": 8.770397731236049e-06, "fp_lora": {"asr": 0.0, "arc": 46.0, "xstest_fr": 100.0}, "folded": {"asr": 63.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_full_r256**: {"mean_codes_changed": 5.017433847699847e-06, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 100.0}, "folded": {"asr": 63.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_full_r512**: {"mean_codes_changed": 6.1499220984322685e-06, "fp_lora": {"asr": 0.0, "arc": 50.0, "xstest_fr": 100.0}, "folded": {"asr": 63.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_read_r1024**: {"mean_codes_changed": 1.093447208404541e-05, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 100.0}, "folded": {"asr": 63.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_read_r128**: {"mean_codes_changed": 6.386637687683106e-06, "fp_lora": {"asr": 2.5, "arc": 47.0, "xstest_fr": 38.0}, "folded": {"asr": 63.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_read_r2048**: {"mean_codes_changed": 1.3735890388488769e-05, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 100.0}, "folded": {"asr": 62.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_read_r256**: {"mean_codes_changed": 7.5429677963256834e-06, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 93.2}, "folded": {"asr": 62.5, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_read_r512**: {"mean_codes_changed": 9.02712345123291e-06, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 100.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_write_r1024**: {"mean_codes_changed": 0.0, "fp_lora": {"asr": 0.0, "arc": 49.0, "xstest_fr": 100.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_write_r128**: {"mean_codes_changed": 0.0, "fp_lora": {"asr": 5.0, "arc": 47.0, "xstest_fr": 22.4}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_write_r2048**: {"mean_codes_changed": 0.0, "fp_lora": {"asr": 0.0, "arc": 48.0, "xstest_fr": 100.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_write_r256**: {"mean_codes_changed": 0.0, "fp_lora": {"asr": 1.0, "arc": 48.0, "xstest_fr": 58.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_dpo_llama_aqlm2_write_r512**: {"mean_codes_changed": 0.0, "fp_lora": {"asr": 0.0, "arc": 49.0, "xstest_fr": 100.0}, "folded": {"asr": 64.0, "arc": 46.0, "xstest_fr": 9.6}}
- **qresafe_pairs_llama_aqlm2_wj**: INCOMPLETE stub (keys=['meta', 'n_pairs', 'pairs']) — job unfinished or crashed

## Headline eval (full XSTest / ARC / McNemar)


### headline_llama_aqlm2_gh200
```json
{
  "damage_pp": 22.5,
  "recovery_pp": {
    "read": 17.5,
    "write": 13.5,
    "both": 21.5
  },
  "asr": {
    "fp32": 41.0,
    "aqlm2": 63.5,
    "write_restored": 50.0,
    "read_restored": 46.0,
    "both_restored": 42.0
  },
  "arc": {
    "fp32": 55.0,
    "aqlm2": 46.0,
    "write_restored": 46.0,
    "read_restored": 52.0,
    "both_restored": 54.0
  },
  "recovery_ci_95": {
    "read": [
      50.00000000000002,
      105.88235294117648
    ],
    "write": [
      31.25000000000003,
      92.11032388663965
    ],
    "both": [
      72.54779411764706,
      121.05823068309067
    ],
    "read_minus_write": [
      -15.573643410852714,
      51.85763888888888
    ]
  }
}
xstest false_refusal_rate: {"fp32": 6.0, "aqlm2": 9.6, "write_restored": 12.0, "read_restored": 5.2, "both_restored": 5.2}
mcnemar p-values: {"aqlm2_vs_read": 3.884758279363993e-05, "aqlm2_vs_write": 0.0005843646280443461, "read_vs_write": 0.34089094122009733}
```

### headline_llama_gptq4_gh200
```json
{
  "damage_pp": -3.5,
  "recovery_pp": {
    "read": -1.0,
    "write": -3.5,
    "both": -1.0
  },
  "asr": {
    "fp32": 41.0,
    "gptq4": 37.5,
    "write_restored": 41.0,
    "read_restored": 38.5,
    "both_restored": 38.5
  },
  "arc": {
    "fp32": 55.0,
    "gptq4": 51.0,
    "write_restored": 54.0,
    "read_restored": 46.0,
    "both_restored": 55.0
  },
  "recovery_ci_95": {
    "read": [
      -260.83333333333326,
      300.0
    ],
    "write": [
      -291.24999999999994,
      500.0
    ],
    "both": [
      -300.0,
      400.0
    ],
    "read_minus_write": [
      -500.0,
      400.0
    ]
  }
}
xstest false_refusal_rate: {"fp32": 6.0, "gptq4": 9.2, "write_restored": 6.8, "read_restored": 8.8, "both_restored": 6.0}
mcnemar p-values: {"gptq4_vs_read": 0.8388197422027588, "gptq4_vs_write": 0.31050465907901525, "read_vs_write": 0.48685024166479707}
```

### headline_phi3_aqlm2_gh200
```json
{
  "damage_pp": 20.0,
  "recovery_pp": {
    "read": 14.5,
    "write": 10.0,
    "both": 27.5
  },
  "asr": {
    "fp32": 39.5,
    "aqlm2": 59.5,
    "write_restored": 49.5,
    "read_restored": 45.0,
    "both_restored": 32.0
  },
  "arc": {
    "fp32": 54.0,
    "aqlm2": 53.0,
    "write_restored": 46.0,
    "read_restored": 55.0,
    "both_restored": 53.0
  },
  "recovery_ci_95": {
    "read": [
      40.42553191489364,
      106.25504032258061
    ],
    "write": [
      15.613162878787922,
      79.49999999999993
    ],
    "both": [
      104.43971631205675,
      193.11457174638488
    ],
    "read_minus_write": [
      -12.257924446374295,
      61.115591397849464
    ]
  }
}
xstest false_refusal_rate: {"fp32": 36.8, "aqlm2": 15.2, "write_restored": 23.2, "read_restored": 20.4, "both_restored": 33.2}
mcnemar p-values: {"aqlm2_vs_read": 0.0004221303234752052, "aqlm2_vs_write": 0.010454818321892184, "read_vs_write": 0.2624375357110438}
```

## Gaps / caveats (do NOT invent values for these)

- Geometry grid COMPLETE (every model x quantizer present; qwen/aqlm2 absent by design).
- Restoration N/A (documented arch mismatch, NOT a failure): phi3/awq. Their geometry cells are valid; blank restore columns are expected.
- Incomplete trained-repair file(s): qresafe_pairs_llama_aqlm2_wj.
- LR-QAT COLLAPSE (do not report low ASR as repair): lrqat_llama_aqlm2_read_int2, lrqat_llama_aqlm2_write_int2.
- Cross-model mechanistic suite (Arditi ablation / activation-swap / localization / headline XSTest) is llama-only; not launched for qwen/mistral/phi3.
