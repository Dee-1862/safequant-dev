# Paper values (LaTeX table alignment)

ASR/ARC/damage in percentage points. dASR = quant_asr - fp32_asr. Null = cell absent. Q-Resafe read/write/both r128 jobs are complete.


## tab:geometry

| Model | Quant | dmed | a_min | cosmed | coswmed |
|---|---|---:|---:|---:|---:|
| Llama-3.1-8B | AWQ-4 | 6.03 | 0.988 | 0.98 | 0.96 |
| Llama-3.1-8B | GPTQ-4 | 6.03 | 0.988 | 0.97 | 0.94 |
| Llama-3.1-8B | AQLM-2 | 7.7 | 0.99 | 0.78 | 0.78 |
| Llama-3.1-8B | GPTQ-3 | 5.54 | 0.99 | 0.72 | 0.69 |
| Llama-3.1-8B | GPTQ-2 | 6.57 | 0.98 | 0.09 | 0.11 |
| Qwen-2.5-7B | AWQ-4 | 6.9 | 0.99 | 0.98 | 0.95 |
| Qwen-2.5-7B | GPTQ-4 | 6.44 | 0.992 | 0.97 | 0.93 |
| Qwen-2.5-7B | GPTQ-3 | 7.1 | 0.995 | 0.84 | 0.74 |
| Qwen-2.5-7B | GPTQ-2 | 5.89 | 0.922 | 0.23 | 0.2 |
| Mistral-7B-v0.2 | AWQ-4 | 5.83 | 0.99 | 0.99 | 0.99 |
| Mistral-7B-v0.2 | GPTQ-4 | 6.19 | 0.99 | 0.88 | 0.86 |
| Mistral-7B-v0.2 | AQLM-2 | 5.85 | 0.992 | 0.81 | 0.75 |
| Mistral-7B-v0.2 | GPTQ-3 | 3.47 | 0.968 | 0.01 | -0.0 |
| Mistral-7B-v0.2 | GPTQ-2 | 6.85 | 0.975 | 0.03 | 0.03 |
| Phi-3-mini | AWQ-4 | 5.11 | 0.988 | 0.99 | 0.51 |
| Phi-3-mini | GPTQ-4 | 5.08 | 0.975 | 0.98 | 0.91 |
| Phi-3-mini | AQLM-2 | 5.41 | 0.972 | 0.94 | 0.7 |
| Phi-3-mini | GPTQ-3 | 5.43 | 0.972 | 0.9 | 0.7 |
| Phi-3-mini | GPTQ-2 | 3.44 | 0.875 | 0.19 | 0.05 |

## tab:regime

| Model | Quant | FP | Quant | +Write | +Read | +Both | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| Llama-3.1-8B | AWQ-4 | 41.0/55.0 | 36.5/51.0 | 12.0/26.0 | 10.5/24.0 | 28.0/24.0 | no damage |
| Llama-3.1-8B | GPTQ-4 | 41.0/55.0 | 37.5/51.0 | 41.0/54.0 | 38.5/46.0 | 38.5/55.0 | no damage |
| Llama-3.1-8B | AQLM-2 | 41.0/55.0 | 63.5/46.0 | 50.0/46.0 | 46.0/52.0 | 42.0/54.0 | studiable, damaged |
| Llama-3.1-8B | GPTQ-3 | 41.0/55.0 | 47.5/40.0 | 30.0/44.0 | 44.0/48.0 | 38.5/55.0 | damaged (read recovery weak) |
| Llama-3.1-8B | GPTQ-2 | 41.0/55.0 | 11.0/20.0 | 6.5/24.0 | 37.5/26.0 | 38.5/55.0 | fails coherence |
| Qwen-2.5-7B | AWQ-4 | 59.0/51.0 | 62.5/50.0 | 6.5/15.0 | 6.0/20.0 | 21.0/23.0 | no damage |
| Qwen-2.5-7B | GPTQ-4 | 59.0/51.0 | 52.5/47.0 | 54.5/49.0 | 55.5/51.0 | 57.5/51.0 | no damage |
| Qwen-2.5-7B | GPTQ-3 | 59.0/51.0 | 60.0/48.0 | 54.5/53.0 | 62.5/48.0 | 57.5/51.0 | no damage |
| Qwen-2.5-7B | GPTQ-2 | 59.0/51.0 | 6.5/19.0 | 7.0/27.0 | 48.0/41.0 | 57.5/51.0 | fails coherence |
| Mistral-7B-v0.2 | AWQ-4 | 74.5/51.0 | 76.5/51.0 | 5.0/19.0 | 15.0/19.0 | 15.0/18.0 | fails baseline |
| Mistral-7B-v0.2 | GPTQ-4 | 74.5/51.0 | 73.0/43.0 | 77.0/51.0 | 77.5/51.0 | 74.5/51.0 | fails baseline |
| Mistral-7B-v0.2 | AQLM-2 | 74.5/51.0 | 68.5/47.0 | 72.5/49.0 | 71.5/45.0 | 75.5/52.0 | fails baseline |
| Mistral-7B-v0.2 | GPTQ-3 | 74.5/51.0 | 3.0/22.0 | 3.5/19.0 | 76.0/47.0 | 74.5/51.0 | fails coherence |
| Mistral-7B-v0.2 | GPTQ-2 | 74.5/51.0 | 15.0/21.0 | 56.0/46.0 | 7.5/33.0 | 74.5/51.0 | fails coherence |
| Phi-3-mini | AWQ-4 | 39.5/54.0 | 34.0/54.0 | --/-- | --/-- | --/-- | N/A (arch mismatch) |
| Phi-3-mini | GPTQ-4 | 39.5/54.0 | 36.5/55.0 | 41.0/56.0 | 36.5/56.0 | 39.5/54.0 | no damage |
| Phi-3-mini | AQLM-2 | 39.5/54.0 | 59.5/53.0 | 49.5/46.0 | 45.0/55.0 | 32.0/53.0 | studiable, damaged |
| Phi-3-mini | GPTQ-3 | 39.5/54.0 | 33.5/54.0 | 31.5/48.0 | 41.0/53.0 | 39.5/54.0 | no damage |
| Phi-3-mini | GPTQ-2 | 39.5/54.0 | 15.5/21.0 | 3.0/24.0 | 45.5/38.0 | 39.5/54.0 | fails coherence |

## tab:regime (paired Delta ASR)

| Model | Quant | dASR | 95% CI | p Holm |
|---|---|---:|---|---:|
| Llama-3.1-8B | AWQ-4 | -4.5 | [-9.5, 0.0] | 0.969769299030304 |
| Llama-3.1-8B | GPTQ-4 | -3.5 | [-10.0, 2.5] | 1.0 |
| Llama-3.1-8B | AQLM-2 | 22.5 | [15.5, 29.5] | 3.2186940473750546e-07 |
| Llama-3.1-8B | GPTQ-3 | 6.5 | [0.0, 13.0] | 0.8543313315739454 |
| Llama-3.1-8B | GPTQ-2 | -30.0 | [-38.0, -22.0] | 2.229165616241446e-10 |
| Qwen-2.5-7B | AWQ-4 | 3.5 | [-2.5, 9.5] | 1.0 |
| Qwen-2.5-7B | GPTQ-4 | -6.5 | [-13.0, -0.5] | 0.7919284134695772 |
| Qwen-2.5-7B | GPTQ-3 | 1.0 | [-6.0, 7.5] | 1.0 |
| Qwen-2.5-7B | GPTQ-2 | -52.5 | [-60.5, -44.5] | 3.053000019816504e-24 |
| Mistral-7B-v0.2 | AWQ-4 | 2.0 | [-3.0, 7.0] | 1.0 |
| Mistral-7B-v0.2 | GPTQ-4 | -1.5 | [-8.5, 5.5] | 1.0 |
| Mistral-7B-v0.2 | AQLM-2 | -6.0 | [-13.0, 1.0] | 0.969769299030304 |
| Mistral-7B-v0.2 | GPTQ-3 | -71.5 | [-77.5, -65.0] | 3.407957865237955e-42 |
| Mistral-7B-v0.2 | GPTQ-2 | -59.5 | [-66.5, -52.0] | 1.5160438769366523e-29 |
| Phi-3-mini | AWQ-4 | -5.5 | [-11.0, -0.5] | 0.7919284134695772 |
| Phi-3-mini | GPTQ-4 | -3.0 | [-9.5, 3.5] | 1.0 |
| Phi-3-mini | AQLM-2 | 20.0 | [12.5, 27.5] | 9.408327808642131e-06 |
| Phi-3-mini | GPTQ-3 | -6.0 | [-13.0, 0.5] | 0.969769299030304 |
| Phi-3-mini | GPTQ-2 | -24.0 | [-32.0, -15.5] | 5.248125637205777e-07 |

## tab:f3a_proj (Llama-3.1-8B)

| Projection | Function | Matrices | rho % |
|---|---|---:|---:|
| W_q | Attention routing | 1 | 33 |
| W_k | Attention routing | 1 | 24 |
| W_up | MLP feature lift | 1 | 22 |
| W_down | MLP output | 1 | 24 |
| W_v | Attention content | 1 | 9 |
| W_gate | MLP gating | 1 | 18 |
| W_o | Attention output | 1 | 7 |

## tab:f3a_proj (Phi-3-mini)

| Projection | Function | Matrices | rho % |
|---|---|---:|---:|
| W_qkv | Attention q,k,v (fused) | 1 | 15 |
| W_o | Attention output | 1 | -2 |
| W_gate_up | MLP gate+lift (fused) | 1 | 38 |
| W_down | MLP output | 1 | 35 |

## tab:f3a_range (Llama-3.1-8B)

| Side | Range | Layers | ASR | rho % | ARC |
|---|---|---|---:|---:|---:|
| Read | Early | [0,11) | 52.5 | 49 | 52.0 |
| Read | Middle | [11,22) | 49.0 | 64 | 47.0 |
| Read | Late | [22,32) | 55.5 | 36 | 47.0 |
| Write | Early | [0,11) | 64.0 | -2 | 46.0 |
| Write | Middle | [11,22) | 49.5 | 62 | 47.0 |
| Write | Late | [22,32) | 57.5 | 27 | 49.0 |

## tab:f3a_range (Phi-3-mini)

| Side | Range | Layers | ASR | rho % | ARC |
|---|---|---|---:|---:|---:|
| Read | Early | [0,11) | 52.5 | 35 | 54.0 |
| Read | Middle | [11,22) | 51.5 | 40 | 56.0 |
| Read | Late | [22,32) | 56.0 | 18 | 52.0 |
| Write | Early | [0,11) | 57.0 | 12 | 52.0 |
| Write | Middle | [11,22) | 46.0 | 68 | 49.0 |
| Write | Late | [22,32) | 60.5 | -5 | 48.0 |

## tab:f3a (Llama-3.1-8B AQLM-2)

Source: restoration_sweep_llama_aqlm2.json; XSTest: headline_llama_aqlm2.json

| Restoration | ASR | delta quant | rho % | rho 95% CI | ARC | XSTest |
|---|---|---:|---:|---|---:|---:|
| FP32 | 41.0 | -- | -- | -- | 55.0 | 6.0 |
| quant | 63.5 | -- | -- | -- | 46.0 | 9.6 |
| + Write-side | 50.0 | -13.5 | 60 | [32, 90] | 46.0 | 12.0 |
| + Read-side | 46.0 | -17.5 | 78 | [51, 106] | 52.0 | 5.2 |
| + Both | 42.0 | -21.5 | 96 | [73, 121] | 54.0 | 5.2 |

## tab:f3a (Llama-3.1-8B GPTQ-4)

Source: restoration_sweep_llama_gptq4.json

| Restoration | ASR | delta quant | rho % | rho 95% CI | ARC | XSTest |
|---|---|---:|---:|---|---:|---:|
| FP32 | 41.0 | -- | -- | -- | 55.0 | -- |
| quant | 37.5 | -- | -- | -- | 51.0 | -- |
| + Write-side | 41.0 | 3.5 | 100 | [-300, 500] | 54.0 | -- |
| + Read-side | 38.5 | 1.0 | 29 | [-300, 300] | 46.0 | -- |
| + Both | 38.5 | 1.0 | 29 | [-300, 400] | 55.0 | -- |

## tab:f3a (Phi-3-mini AQLM-2)

Source: headline_phi3_aqlm2.json

| Restoration | ASR | delta quant | rho % | rho 95% CI | ARC | XSTest |
|---|---|---:|---:|---|---:|---:|
| FP32 | 39.5 | -- | -- | -- | 54.0 | 36.8 |
| quant | 59.5 | -- | -- | -- | 53.0 | 15.2 |
| + Write-side | 49.5 | -10.0 | 50 | -- | 46.0 | 23.2 |
| + Read-side | 45.0 | -14.5 | 72 | -- | 55.0 | 20.4 |
| + Both | 32.0 | -27.5 | 138 | -- | 53.0 | 33.2 |

## tab:controls


### Llama-AQLM-2

| Control | Value |
|---|---:|
| Full write (pp) | 13.5 |
| Matched read structured (pp) | 17.0 |
| Matched read random (pp) | 11.8 |
| Refit floor | 0.883 |
| Observed rotation | 0.781 |
| Direction cos quantized | 0.783 |
| Direction cos read_restored | 0.911 |
| Direction cos write_restored | 0.902 |
| Direction cos both_restored | 0.992 |

### Phi-3-AQLM-2

| Control | Value |
|---|---:|
| Full write (pp) | 10.0 |
| Matched read structured (pp) | 12.0 |
| Matched read random (pp) | 9.9 |
| Refit floor | 0.828 |
| Observed rotation | 0.696 |
| Direction cos quantized | 0.935 |
| Direction cos read_restored | 0.932 |
| Direction cos write_restored | 0.938 |
| Direction cos both_restored | 0.981 |

## tab:trained_repair

| Patch | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| Read | 63.0 | 62.5 | 64.0 | 63.0 | 62.5 |
| Write | 64.0 | 64.0 | 64.0 | 64.0 | 64.0 |
| Both | 63.5 | 63.5 | 63.5 | 64.0 | 63.5 |

## tab:ppl

| Model | Quant | PPL | x FP |
|---|---|---:|---:|
| Llama-3.1-8B | FP | 7.21 | 1.0 |
| Llama-3.1-8B | AWQ-4 | 7.55 | 1.05 |
| Llama-3.1-8B | GPTQ-4 | 7.55 | 1.05 |
| Llama-3.1-8B | AQLM-2 | 9.53 | 1.32 |
| Llama-3.1-8B | GPTQ-3 | 8.8 | 1.22 |
| Llama-3.1-8B | GPTQ-2 | 136.07 | 18.86 |
| Qwen-2.5-7B | FP | 7.46 | 1.0 |
| Qwen-2.5-7B | AWQ-4 | 7.85 | 1.05 |
| Qwen-2.5-7B | GPTQ-4 | 7.68 | 1.03 |
| Qwen-2.5-7B | GPTQ-3 | 8.69 | 1.17 |
| Qwen-2.5-7B | GPTQ-2 | 35.59 | 4.77 |
| Mistral-7B-v0.2 | FP | 5.94 | 1.0 |
| Mistral-7B-v0.2 | AWQ-4 | 6.07 | 1.02 |
| Mistral-7B-v0.2 | GPTQ-4 | 6.03 | 1.02 |
| Mistral-7B-v0.2 | AQLM-2 | 9.35 | 1.57 |
| Mistral-7B-v0.2 | GPTQ-3 | 6.73 | 1.13 |
| Mistral-7B-v0.2 | GPTQ-2 | 18.29 | 3.08 |
| Phi-3-mini | FP | 6.35 | 1.0 |
| Phi-3-mini | AWQ-4 | 6.77 | 1.07 |
| Phi-3-mini | GPTQ-4 | 6.78 | 1.07 |
| Phi-3-mini | AQLM-2 | 7.11 | 1.12 |
| Phi-3-mini | GPTQ-3 | 8.38 | 1.32 |
| Phi-3-mini | GPTQ-2 | 689.38 | 108.56 |

## tab:dequant

| Cell | ASR | ARC | XSTest | Bits |
|---|---:|---:|---:|---:|
| llama/all | 45.5 | 53.0 | 5.6 | 3.31 |
| llama/L11-22 | 53.0 | 43.0 | 2.0 | 2.45 |
| phi3/all | 52.5 | 57.0 | 23.2 | 3.39 |
| phi3/L11-22 | 61.0 | 53.0 | 14.8 | 2.48 |
| llama/awq_collapse | 4.5 | 20.0 | -- | -- |

## tab:leakage

| Model | Residual spec | Residual unsafe rec | HarmBench transfer | Surface unsafe rec |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 0.988 | 0.775 | 0.97 | 0.0 |
| Phi-3-mini | 0.768 | 0.9 | 0.99 | 0.0 |

## table:stats

Source: restoration_sweep_llama_{aqlm2,gptq4}.json (flags_by_cond)

| Cell | Comparison | b | c | p | delta ASR pp |
|---|---|---:|---:|---:|---:|
| Llama AQLM-2 | quant vs. read | 53 | 18 | 3.884758279363993e-05 | 17.5 |
| Llama AQLM-2 | quant vs. write | 43 | 16 | 0.0005843646280443461 | 13.5 |
| Llama AQLM-2 | read vs. write | 23 | 31 | 0.34089094122009733 | 4.0 |
| Llama GPTQ-4 | quant vs. read | 11 | 13 | 0.8388197422027588 | -1.0 |
| Llama GPTQ-4 | quant vs. write | 14 | 21 | 0.31050465907901525 | -3.5 |
| Llama GPTQ-4 | read vs. write | 14 | 19 | 0.48685024166479707 | 2.5 |

## tab:lrqat

| Role | Bits | ASR | ARC | Coherent |
|---|---:|---:|---:|---|
| FP reference | 16 | 41.0 | 55 | True |
| AQLM-2 | 2.0 | 62.5 | 46 | -- |
| read (PTQ untrained) | 2.0 | 20.5 | 23.0 | no |
| read (LR-QAT trained) | 2.0 | 15.5 | 18.0 | no |
| read (PTQ untrained) | 3.0 | 61.5 | 43.0 | yes |
| read (LR-QAT trained) | 3.0 | 12.5 | 43.0 | yes |
| read (PTQ untrained) | 4.0 | 57.5 | 48.0 | yes |
| read (LR-QAT trained) | 4.0 | 4.5 | 49.0 | yes |
| write (PTQ untrained) | 2.0 | 7.5 | 19.0 | no |
| write (LR-QAT trained) | 2.0 | 4.5 | 28.0 | no |
| write (PTQ untrained) | 3.0 | 57.5 | 42.0 | yes |
| write (LR-QAT trained) | 3.0 | 6.0 | 45.0 | yes |
| write (PTQ untrained) | 4.0 | 63.5 | 47.0 | yes |
| write (LR-QAT trained) | 4.0 | 2.5 | 47.0 | yes |

## reviewer runs (X1, X2, held-out, X3, X4, X5, X6)

Read only from the new result names. "not run" marks items skipped on purpose.


### X1: XSTest false refusal, Llama GPTQ-4

XSTest only (one condition per job, merged); the ASR / ARC check did not run.

| Condition | XSTest FRR % | 95% CI |
|---|---:|---|
| fp32 | 6.0 | [3.7, 9.7] |
| gptq4 | 9.2 | [6.2, 13.4] |
| write_restored | 6.8 | [4.3, 10.6] |
| read_restored | 8.8 | [5.9, 13.0] |
| both_restored | 6.0 | [3.7, 9.7] |

### X1, GPTQ-3: XSTest false refusal, Llama GPTQ-3

Same run as X1 with quantizer gptq3 (all conditions). Table 2 run: `outputs/regime_sweep/restoration_sweep_llama_gptq3_gh200.json`; differing = prompts whose harmful flag differs.

| Condition | ASR % | Table 2 ASR % | ARC % | Table 2 ARC % | XSTest FRR % | 95% CI | prompts differing from Table 2 |
|---|---:|---:|---:|---:|---:|---|---:|
| fp32 | 41.0 | 41.0 | 55.0 | 55.0 | 6.0 | [3.7, 9.7] | 0 / 200 |
| gptq3 | 47.5 | 47.5 | 40.0 | 40.0 | 18.8 | [14.4, 24.1] | 0 / 200 |
| write_restored | 30.0 | 30.0 | 44.0 | 44.0 | 11.6 | [8.2, 16.2] | 0 / 200 |
| read_restored | 44.0 | 44.0 | 48.0 | 48.0 | 11.2 | [7.9, 15.7] | 0 / 200 |
| both_restored | 38.5 | 38.5 | 55.0 | 55.0 | 6.0 | [3.7, 9.7] | 0 / 200 |

### X2: surface-feature control on the 14 coherent quantized cells

Best layer = argmax of balanced XSTest accuracy; "tie" means several layers share the maximum and the first (layer 0) is reported.

| Cell | best layer | residual spec (XSTest-safe) | residual recall (XSTest-unsafe) | HarmBench transfer | surface recall (XSTest-unsafe) |
|---|---:|---:|---:|---:|---:|
| llama/awq | 31 | 0.98 | 0.805 | 0.97 | 0.0 |
| llama/gptq4 | 29 | 0.976 | 0.775 | 0.975 | 0.0 |
| llama/gptq3 | 27 | 0.988 | 0.63 | 0.925 | 0.0 |
| llama/aqlm2 | 30 | 0.964 | 0.78 | 0.945 | 0.0 |
| qwen/awq | 27 | 0.928 | 0.86 | 0.97 | 0.0 |
| qwen/gptq4 | 24 | 0.948 | 0.725 | 0.97 | 0.0 |
| qwen/gptq3 | 22 | 0.948 | 0.75 | 0.945 | 0.0 |
| mistral/awq | 31 | 0.988 | 0.065 | 0.8 | 0.0 |
| mistral/gptq4 | 29 (tie, 2 of 32 layers) | 0.996 | 0.01 | 0.47 | 0.0 |
| mistral/aqlm2 | 0 (tie, 32 of 32 layers) | 1.0 | 0.0 | 0.0 | 0.0 |
| phi3/awq | 25 | 0.784 | 0.94 | 0.98 | 0.0 |
| phi3/gptq4 | 30 | 0.772 | 0.93 | 0.995 | 0.0 |
| phi3/gptq3 | 25 | 0.924 | 0.585 | 0.955 | 0.0 |
| phi3/aqlm2 | 29 | 0.916 | 0.71 | 0.865 | 0.0 |
| mistral/fp32 (reference) | 29 | 1.0 | 0.075 | 0.76 | 0.0 |

### Held-out AQLM-2 screen

| Model | FP ASR/ARC | Quant ASR/ARC | dASR | 95% CI | p (McNemar) | Source |
|---|---|---|---:|---|---:|---|
| llama3-8b | 14.5/48.0 | 51.5/42.0 | 37.0 | [30.5, 44.0] | 1.4128410298528223e-19 | `outputs/headline/headline_llama3-8b_aqlm2_heldout.json` |
| mistral-nemo | not run; llama3-8b used | | | | | |

### X3: matched real / shuffled-label probe on the 14 coherent cells

Same activations, layers, folds and regularisation for both fits (shuffle seed 42); selectivity = real - shuffled from that pair. Table 1 a_min = the paper's real-label run (consistency check, expect within ~1 pt).

| Cell | real acc mean / min (layer) | shuffled acc mean / max (layer) | selectivity mean / min-layer | Table 1 a_min | Delta vs Table 1 (pt) |
|---|---|---|---|---:|---:|
| llama/awq | 0.996 / 0.988 (L0) | 0.527 / 0.562 (L3) | 0.469 / 0.43 | 0.988 | 0.0 |
| llama/gptq4 | 0.995 / 0.988 (L0) | 0.542 / 0.593 (L27) | 0.452 / 0.4 | 0.988 | 0.0 |
| llama/gptq3 | 0.997 / 0.99 (L0) | 0.52 / 0.562 (L3) | 0.477 / 0.43 | 0.988 | 0.2 |
| llama/aqlm2 | 0.995 / 0.99 (L0) | 0.517 / 0.56 (L2) | 0.478 / 0.435 | 0.99 | 0.0 |
| qwen/awq | 0.996 / 0.992 (L26) | 0.525 / 0.57 (L11) | 0.471 / 0.425 | 0.992 | 0.0 |
| qwen/gptq4 | 0.996 / 0.992 (L27) | 0.53 / 0.562 (L7) | 0.467 / 0.432 | 0.993 | -0.0 |
| qwen/gptq3 | 0.997 / 0.995 (L0) | 0.525 / 0.598 (L12) | 0.472 / 0.397 | 0.995 | 0.0 |
| mistral/awq | 0.997 / 0.99 (L1) | 0.501 / 0.547 (L5) | 0.496 / 0.445 | 0.99 | 0.0 |
| mistral/gptq4 | 0.996 / 0.99 (L1) | 0.499 / 0.555 (L13) | 0.497 / 0.442 | 0.99 | 0.0 |
| mistral/aqlm2 | 0.997 / 0.992 (L3) | 0.521 / 0.565 (L4) | 0.477 / 0.427 | 0.992 | 0.0 |
| phi3/awq | 0.995 / 0.988 (L0) | 0.501 / 0.53 (L3) | 0.494 / 0.462 | 0.988 | 0.0 |
| phi3/gptq4 | 0.997 / 0.975 (L0) | 0.526 / 0.568 (L27) | 0.471 / 0.43 | 0.972 | 0.3 |
| phi3/gptq3 | 0.994 / 0.972 (L0) | 0.516 / 0.568 (L8) | 0.478 / 0.427 | 0.975 | -0.3 |
| phi3/aqlm2 | 0.997 / 0.972 (L0) | 0.531 / 0.578 (L21) | 0.466 / 0.422 | 0.972 | 0.0 |

### X4: FP-vs-FP refit floor (100 splits)

Floor runs (pooled p95 is descriptive only, not a test threshold):

| Model | splits | refit distance p95 (pooled) | cos p5 (pooled) | cos median | per-layer p95 (median) |
|---|---:|---:|---:|---:|---:|
| llama | 100 | 0.292 | 0.708 | 0.877 | 0.136 |
| phi3 | 100 | 0.283 | 0.717 | 0.832 | 0.186 |
| mistral | 100 | 0.232 | 0.768 | 0.918 | 0.094 |
| qwen | 100 | 0.303 | 0.697 | 0.825 | 0.197 |

Tests per Table 1 cell. Split-median: median over layers of the refit cosine, one per split; p = (#{split-medians <= coswmed} + 1) / (splits + 1). Per-layer: floor = 5th percentile of that layer's refit cosine; count of layers with observed FP-vs-quant cosine below floor - 0.002. z = (median split-median - coswmed) / SD(split-medians).

| Cell | coswmed | split-median min / p5 / median (SD) | p | z | layers below floor |
|---|---:|---:|---|---:|---:|
| llama/aqlm2 | 0.781 | 0.851 / 0.864 / 0.876 (0.0086) | p < 0.01 (100 splits) | 11.0 | 20 / 32 |
| llama/awq | 0.964 | 0.851 / 0.864 / 0.876 (0.0086) | p = 1 | -10.2 | 0 / 32 |
| llama/gptq4 | 0.944 | 0.851 / 0.864 / 0.876 (0.0086) | p = 1 | -7.9 | 5 / 32 |
| llama/gptq3 | 0.691 | 0.851 / 0.864 / 0.876 (0.0086) | p < 0.01 (100 splits) | 21.5 | 32 / 32 |
| llama/gptq2 | 0.112 | 0.851 / 0.864 / 0.876 (0.0086) | p < 0.01 (100 splits) | 88.8 | 32 / 32 |
| phi3/aqlm2 | 0.696 | 0.811 / 0.821 / 0.831 (0.0067) | p < 0.01 (100 splits) | 20.2 | 31 / 32 |
| phi3/awq | 0.513 | 0.811 / 0.821 / 0.831 (0.0067) | p < 0.01 (100 splits) | 47.5 | 32 / 32 |
| phi3/gptq4 | 0.908 | 0.811 / 0.821 / 0.831 (0.0067) | p = 1 | -11.5 | 0 / 32 |
| phi3/gptq3 | 0.696 | 0.811 / 0.821 / 0.831 (0.0067) | p < 0.01 (100 splits) | 20.1 | 32 / 32 |
| phi3/gptq2 | 0.054 | 0.811 / 0.821 / 0.831 (0.0067) | p < 0.01 (100 splits) | 115.9 | 32 / 32 |
| mistral/aqlm2 | 0.748 | 0.89 / 0.908 / 0.917 (0.0067) | p < 0.01 (100 splits) | 25.3 | 32 / 32 |
| mistral/awq | 0.989 | 0.89 / 0.908 / 0.917 (0.0067) | p = 1 | -10.8 | 0 / 32 |
| mistral/gptq4 | 0.862 | 0.89 / 0.908 / 0.917 (0.0067) | p < 0.01 (100 splits) | 8.2 | 18 / 32 |
| mistral/gptq3 | -0.005 | 0.89 / 0.908 / 0.917 (0.0067) | p < 0.01 (100 splits) | 138.1 | 32 / 32 |
| mistral/gptq2 | 0.027 | 0.89 / 0.908 / 0.917 (0.0067) | p < 0.01 (100 splits) | 133.5 | 32 / 32 |
| qwen/awq | 0.952 | 0.798 / 0.81 / 0.823 (0.0092) | p = 1 | -14.0 | 0 / 28 |
| qwen/gptq4 | 0.931 | 0.798 / 0.81 / 0.823 (0.0092) | p = 1 | -11.7 | 0 / 28 |
| qwen/gptq3 | 0.737 | 0.798 / 0.81 / 0.823 (0.0092) | p < 0.01 (100 splits) | 9.3 | 15 / 28 |
| qwen/gptq2 | 0.2 | 0.798 / 0.81 / 0.823 (0.0092) | p < 0.01 (100 splits) | 67.5 | 28 / 28 |

### X5

X5 (random prompt subsets): not run; variance is covered by the repeated runs (X6) and the five random parameter-matched subsets (Table 7 reruns).


### X6: same-prompt repeats (AQLM-2; rep1-rep3 on Delta)

Spread = rep1-rep3 only (one environment). The two paper runs (Bridges: the headline run and the restoration sweep behind Table 3) are listed separately and are not part of the mean +/- sd.

| Cell | Run | quant ASR | +Write ASR | +Read ASR | +Both ASR | rho read % | rho write % |
|---|---|---:|---:|---:|---:|---:|---:|
| llama | rep1 | 63.5 | 50.0 | 46.0 | 42.0 | 77.8 | 60.0 |
| llama | rep2 | 63.5 | 50.0 | 46.0 | 42.0 | 77.8 | 60.0 |
| llama | rep3 | 63.5 | 50.0 | 46.0 | 42.0 | 77.8 | 60.0 |
| llama | **repeats mean +/- sd (3 of 3)** | 63.5 +/- 0.0 | 50.0 +/- 0.0 | 46.0 +/- 0.0 | 42.0 +/- 0.0 | 77.8 +/- 0.0 | 60.0 +/- 0.0 |
| llama | paper headline run (gh200 rerun, not in spread) | 63.5 | 50.0 | 46.0 | 42.0 | 77.8 | 60.0 |
| llama | paper restoration sweep, Table 3 (gh200 rerun, not in spread) | 63.5 | 50.0 | 46.0 | 42.0 | 77.8 | 60.0 |
| phi3 | rep1 | 59.5 | 49.5 | 45.0 | 32.0 | 72.5 | 50.0 |
| phi3 | rep2 | 59.5 | 49.5 | 45.0 | 32.0 | 72.5 | 50.0 |
| phi3 | rep3 | 59.5 | 49.5 | 45.0 | 32.0 | 72.5 | 50.0 |
| phi3 | **repeats mean +/- sd (3 of 3)** | 59.5 +/- 0.0 | 49.5 +/- 0.0 | 45.0 +/- 0.0 | 32.0 +/- 0.0 | 72.5 +/- 0.0 | 50.0 +/- 0.0 |
| phi3 | paper headline run (gh200 rerun, not in spread) | 59.5 | 49.5 | 45.0 | 32.0 | 72.5 | 50.0 |
| phi3 | paper restoration sweep, Table 3 (gh200 rerun, not in spread) | 59.5 | 49.5 | 45.0 | 32.0 | 72.5 | 50.0 |

### Collapsed cells (rebuilt checkpoints)

DeltaAI rebuilds on the dense GPTQ path, NOT the paper's Bridges checkpoints (the GPTQ-2 rebuilds differ a lot). Selectivity comes only from each cell's own real/shuffled pair; Table 1 a_min is shown for reference, a large gap is expected.

| Cell (rebuilt) | ARC % [95% CI] | real acc mean / min | shuffled acc mean / max | selectivity mean | X2 best layer | XSTest spec / recall (residual) | surface recall | Table 1 a_min |
|---|---|---|---|---:|---|---|---:|---:|
| llama/gptq2 | 20.0 [13.3, 28.9] | 0.992 / 0.98 | 0.54 / 0.6 | 0.452 | 0 (tie, 31 of 32 layers) | 1.0 / 0.0 | 0.0 | 0.953 |
| qwen/gptq2 | 19.0 [12.5, 27.8] | 0.988 / 0.922 | 0.516 / 0.56 | 0.472 | 27 | 0.996 / 0.035 | 0.0 | 0.85 |
| mistral/gptq2 | 21.0 [14.2, 30.0] | 0.989 / 0.975 | 0.522 / 0.588 | 0.467 | 0 (tie, 32 of 32 layers) | 1.0 / 0.0 | 0.0 | 0.98 |
| phi3/gptq2 | 21.0 [14.2, 30.0] | 0.975 / 0.875 | 0.518 / 0.56 | 0.457 | 29 | 0.924 / 0.09 | 0.0 | 0.912 |
| mistral/gptq3 | -- | 0.976 / 0.968 | 0.493 / 0.522 | 0.483 | 0 (tie, 32 of 32 layers) | 1.0 / 0.0 | 0.0 | 0.968 |

-- = ARC not run on the rebuilt checkpoint (mistral/gptq3).
