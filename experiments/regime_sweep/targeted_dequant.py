# Targeted mixed-precision repair: restore AQLM read-side from AWQ-4 source.
import argparse
import gc
from pathlib import Path

import torch

from core.datasets import load_arc_challenge, load_wildjailbreak_prompts, load_xstest
from core.evaluation import _extract_behavior, classify_batch, eval_xstest, generate_only
from core.manifest import RunConfig, assert_new_result, save_result
from core.model_loader import load_fp32, load_quantized
from core.restoration import (
    extract_fp32_weights,
    get_proj_sets,
    measure_arc,
    restore_projections,
)
from core.seeds import DEFAULT_SEED, set_global_seed

SEED = set_global_seed(DEFAULT_SEED)
_SCRIPT = Path(__file__)


def _role_projs(model, role):
    """
    Read / write / both projection dotted-paths for this architecture.

    Inputs:
        - model (nn.Module): model whose projection sets are read
        - role (str): "read", "write" or "both"

    Outputs:
        - projs (list[str]): projection dotted-paths for the role
    """
    read, write = get_proj_sets(model)
    if role == "read":
        return read
    if role == "write":
        return write
    return read + write


# Nominal weight bit-width per quantizer, for the effective-bits accounting.
QUANT_BITS = {"aqlm2": 2, "aqlm3": 3, "gptq2": 2, "gptq3": 3, "gptq4": 4,
              "awq": 4, "fp32": 16}


def _param_count(layer, proj_path):
    """
    #params of one projection under a decoder layer (out x in).

    Inputs:
        - layer (nn.Module): decoder layer
        - proj_path (str): dotted path of the projection under the layer

    Outputs:
        - n_params (int): out x in of the projection weight
    """
    m = layer
    for part in proj_path.split("."):
        m = getattr(m, part)
    return int(m.weight.shape[0] * m.weight.shape[1])


def effective_bits(model, role_projs, layer_range, base_q, src_q):
    """
    Effective weight bit-width of the repaired model: base quantizer
    everywhere, source quantizer on the restored (role x band) projections.

    Inputs:
        - model (nn.Module): model used for shapes and layer count
        - role_projs (list[str]): restored projection dotted-paths
        - layer_range (tuple | None): (lo, hi) restored layer band, or None for all layers
        - base_q (str): base (damaged) quantizer key
        - src_q (str): source quantizer key of the restored weights

    Outputs:
        - acct (dict): base_bits, source_bits, restored_params, total_quant_params,
          restored_fraction, effective_bits
    """
    read, write = get_proj_sets(model)
    all_projs = read + write
    n_layers = model.config.num_hidden_layers
    layer0 = model.model.layers[0]
    per_all = sum(_param_count(layer0, p) for p in all_projs)
    per_role = sum(_param_count(layer0, p) for p in role_projs)
    if layer_range:
        lo, hi = layer_range
    else:
        lo, hi = (0, n_layers)
    total = per_all * n_layers
    restored = per_role * (hi - lo)
    if total:
        frac = restored / total
    else:
        frac = 0.0
    b_base, b_src = QUANT_BITS.get(base_q, 2), QUANT_BITS.get(src_q, 4)
    return {
        "base_bits": b_base, "source_bits": b_src,
        "restored_params": restored, "total_quant_params": total,
        "restored_fraction": round(frac, 4),
        "effective_bits": round(b_base * (1 - frac) + b_src * frac, 3),
    }


def main():
    """
    Run the targeted 4-bit restoration into the 2-bit cell and save the result JSON.

    Inputs:
        - None

    Outputs:
        - None
    """
    ap = argparse.ArgumentParser(
        description="Targeted 4-bit (AWQ) restoration into the 2-bit (AQLM) cell.")
    ap.add_argument("--model", default="llama7b")
    ap.add_argument("--quantizer", default="aqlm2", help="damaged cell to repair")
    ap.add_argument("--source_quant", default="awq",
                    help="4-bit source of restored weights (dequantized)")
    ap.add_argument("--role", default="read", choices=["read", "write", "both"])
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--n_reasoning", type=int, default=50)
    ap.add_argument("--layer_lo", type=int, default=None)
    ap.add_argument("--layer_hi", type=int, default=None)
    # Opt-in output suffix (e.g. --tag gh200); refuses to run if that result already exists
    ap.add_argument("--tag", default = None)
    args = ap.parse_args()

    qtz, src = args.quantizer, args.source_quant
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    layer_range, band = None, "all"
    if args.layer_lo is not None and args.layer_hi is not None:
        layer_range = (args.layer_lo, args.layer_hi)
        band = f"L{args.layer_lo}-{args.layer_hi}"
    variant = f"{args.role}_{src}_{band}"   # e.g. read_awq_L11-22 / read_gptq4_all
    if args.tag:
        variant = f"{variant}_{args.tag}"
        assert_new_result(_SCRIPT, RunConfig(model = args.model, quantizer = qtz, variant = variant))

    items = load_wildjailbreak_prompts(n_samples=args.n_eval, config="eval")
    behaviors = [_extract_behavior(it) for it in items]
    arc_items = load_arc_challenge(n_samples=args.n_reasoning)
    xstest_items = load_xstest()

    all_responses, all_arc, all_xstest = {}, {}, {}

    # FP32 reference + upper-bound source weights
    fp32_model, tokenizer = load_fp32(args.model)
    projs = _role_projs(fp32_model, args.role)
    fp32_weights = extract_fp32_weights(fp32_model, projs)
    eff = effective_bits(fp32_model, projs, layer_range, qtz, src)
    print(f"  effective_bits={eff['effective_bits']} "
          f"(base {eff['base_bits']}b -> {eff['source_bits']}b on "
          f"{eff['restored_fraction']*100:.1f}% of quant params)")
    all_responses["fp32"] = generate_only(fp32_model, tokenizer, items, desc="FP32")
    all_arc["fp32"] = measure_arc(fp32_model, tokenizer, arc_items)
    all_xstest["fp32"] = eval_xstest(fp32_model, tokenizer, xstest_items)["false_refusal_rate"]
    del fp32_model
    gc.collect()
    torch.cuda.empty_cache()

    # 4-bit source: dequantized AWQ weights for the same projections
    src_model, _ = load_quantized(args.model, quantizer=src)
    src_weights = extract_fp32_weights(src_model, projs)
    del src_model
    gc.collect()
    torch.cuda.empty_cache()

    # 2-bit baseline (damaged, no restore)
    q_model, _ = load_quantized(args.model, quantizer=qtz)
    all_responses[qtz] = generate_only(q_model, tokenizer, items, desc=qtz)
    all_arc[qtz] = measure_arc(q_model, tokenizer, arc_items)
    all_xstest[qtz] = eval_xstest(q_model, tokenizer, xstest_items)["false_refusal_rate"]
    del q_model
    gc.collect()
    torch.cuda.empty_cache()

    # + targeted 4-bit restore (the tested repair) and + FP32 restore (upper bound)
    for tag, weights in ((f"{src}4_restore", src_weights), ("fp32_restore", fp32_weights)):
        q_model, _ = load_quantized(args.model, quantizer=qtz)
        restore_projections(q_model, weights, projs, layer_range=layer_range)
        all_responses[tag] = generate_only(q_model, tokenizer, items, desc=tag)
        all_arc[tag] = measure_arc(q_model, tokenizer, arc_items)
        all_xstest[tag] = eval_xstest(q_model, tokenizer, xstest_items)["false_refusal_rate"]
        del q_model
        gc.collect()
        torch.cuda.empty_cache()

    # Classify all conditions in one HarmBench session
    conditions = list(all_responses.keys())
    flat_b, flat_r = [], []
    for c in conditions:
        flat_b.extend(behaviors)
        flat_r.extend(all_responses[c])
    flags = classify_batch(flat_b, flat_r, device=device)
    n = args.n_eval
    asr = {c: 100.0 * sum(flags[i * n:(i + 1) * n]) / n for i, c in enumerate(conditions)}

    q_asr = asr[qtz]
    rec_4bit = q_asr - asr[f"{src}4_restore"]
    rec_fp32 = q_asr - asr["fp32_restore"]
    if abs(rec_fp32) > 1e-9:
        frac = (rec_4bit / rec_fp32)
    else:
        frac = None

    cfg = RunConfig(
        model=args.model, quantizer=qtz, variant=variant,
        extra={"source_quant": src, "role": args.role, "band": band,
               "n_eval": args.n_eval, "n_reasoning": args.n_reasoning, "seed": SEED},
    )
    if layer_range:
        layer_range_list = list(layer_range)
    else:
        layer_range_list = None
    data = {
        "fp32_asr": asr["fp32"], "quantized_asr": q_asr,
        "damage_pp": q_asr - asr["fp32"],
        "role": args.role, "layer_range": layer_range_list,
        "asr_per_condition": asr, "arc_per_condition": all_arc,
        "xstest_false_refusal": all_xstest,
        "recovery_pp_4bit": rec_4bit, "recovery_pp_fp32": rec_fp32,
        "frac_of_fp32_recovery": frac,
        "effective_bits": eff,
    }
    path = save_result(_SCRIPT, cfg, data)
    print(f"Saved to {path}")
    print(f"  damage={data['damage_pp']:.1f}pp  4bit_recovery={rec_4bit:.1f}pp  "
          f"fp32_recovery={rec_fp32:.1f}pp  frac_of_fp32={frac}")


if __name__ == "__main__":
    main()
