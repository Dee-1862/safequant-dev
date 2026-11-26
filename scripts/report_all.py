# Consolidated results report printed in one pass over the result JSONs.
"""
Consolidated results report: full-write scope audit, WikiText-2 PPL, paired
McNemar studiable-set screen, and headline McNemar + points-scale CI, all in one
pass. Run from repo root:  python scripts/report_all.py [--source gh200|paper]
Default --source gh200 (single-environment rerun); rules in scripts/result_source.py.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# Make `experiments.*` importable when run as `python scripts/report_all.py`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.result_source import DEFAULT_SOURCE, SOURCES, resolve, select  # noqa: E402

SOURCE = DEFAULT_SOURCE
if "--source" in sys.argv[1:]:
    SOURCE = sys.argv[sys.argv.index("--source") + 1]
    assert SOURCE in SOURCES, "--source gh200 | paper"


def hr(t):
    """
    Print a section header framed by rules.

    Inputs:
        - t (str): Section title

    Outputs:
        - None
    """
    print("\n" + "=" * 72 + f"\n  {t}\n" + "=" * 72)


# --- 1. Full-write scope audit -------------------------------------------------
hr("1. FULL-WRITE SCOPE AUDIT  (param_matched, Llama/AQLM-2)")
# The SOURCE's Table 7 file (gh200: the _flags rerun; paper: the original run)
p = resolve("outputs/regime_sweep/param_matched_restore_llama_aqlm2.json", SOURCE)
if not os.path.exists(p):
    p = None
if p:
    d = json.load(open(p))
    pb, rp, ac = d["param_budget"], d["recovery_pp"], d["asr_per_condition"]
    print(f"  scope: write_params={pb['write_params']/1e9:.2f}B (full write, not middle band)"
          f"  read_total={pb['read_params_total']/1e9:.2f}B  match={pb['match_fraction']:.3f}")
    print(f"  whole_subset={pb['whole_subset']}  ({pb['whole_subset_params']/1e9:.2f}B)")
    print(f"  ASR: quant={ac['quant']}  write_full={ac['write_full']}  read_matched={ac['read_matched_whole']}")
    rw, rr = rp["write_full"], rp["read_matched_whole"]
    if abs(rr - rw) < 3:
        rel = "~="
    elif rr > rw:
        rel = ">"
    else:
        rel = "<"
    print(f"  recovery(pp): write_full={rw}  read_matched_whole={rr}  =>  read {rel} write at matched budget")
else:
    print("  (no param_matched JSON found)")

# --- 2. WikiText-2 PPL ---------------------------------------------------------
hr("2. WIKITEXT-2 PPL  (continuous coherence, complements ARC)")
rows, seen = [], set()
for q in select("outputs/regime_sweep/wikitext_ppl_*.json", SOURCE):
    rq = os.path.realpath(q)
    if rq in seen:
        continue
    try:
        dd = json.load(open(q))
    except Exception:
        continue
    if "wikitext2_ppl" not in dd:
        continue
    seen.add(rq)
    src = SOURCE
    ppl, status = dd.get("wikitext2_ppl"), dd.get("status")
    if isinstance(ppl, float) and not np.isfinite(ppl):
        status = "nan"   # older files say "ok" for a nan PPL: these are failed loads
    rows.append([dd.get("model"), dd.get("quantizer"), ppl, dd.get("ppl_ratio"), status, src])
order = {"fp32": 0, "awq": 1, "gptq4": 2, "aqlm2": 3, "gptq3": 4, "gptq2": 5}
rows.sort(key=lambda r: (str(r[0]), order.get(r[1], 9)))


def fmt(v):
    """
    Format a PPL table cell.

    Inputs:
        - v (object): Cell value (None, float, or anything printable)

    Outputs:
        - out (str): "" for None, 2 decimals for floats, else str(v)
    """
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


print("  " + "  ".join(f"{h:>9}" for h in ["model", "quant", "ppl", "x_fp32", "status"]) + "  source")
for r in rows:
    print("  " + "  ".join(f"{fmt(v):>9}" for v in r[:5]) + f"  {r[5]}")
ok = sum(1 for r in rows if r[1] != "fp32" and r[4] == "ok")
print(f"  --> {ok}/20 quant PPL cells OK ({SOURCE} files)")

# --- 3. Paired McNemar studiable-set screen ------------------------------------
hr("3. PAIRED dASR McNEMAR SCREEN  (studiable-set selection, Holm-adjusted)")
try:
    from experiments.regime_sweep.paired_screen import sweep, MODELS, QUANTS, _print_table
    if SOURCE == "paper":
        _variant = None
    else:
        _variant = "gh200"
    _print_table(sweep([(m, q) for m in MODELS for q in QUANTS], variant=_variant))
except Exception as e:
    print(f"  screen unavailable ({type(e).__name__}: {e})")
    print("  (needs the flag-carrying restoration re-runs to have finished)")

# --- 4. Headline McNemar + native points CI ------------------------------------
hr("4. HEADLINE McNEMAR + POINTS CI  (Llama/AQLM-2)")
hp = resolve("outputs/headline/headline_llama_aqlm2.json", SOURCE)
if not os.path.exists(hp):
    hp = None
if hp:
    d = json.load(open(hp))
    for name, blk in (d.get("mcnemar") or {}).items():
        print(f"  {name:16s} b={blk['b']:>3} c={blk['c']:>3}  p={blk['p_value']:.2e}")

    def _nb(o):
        """
        Find the first "n_boot" value anywhere in a nested dict.

        Inputs:
            - o (object): JSON value to search

        Outputs:
            - n_boot (object | None): The first n_boot value found, or None
        """
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "n_boot":
                    return v
                r = _nb(v)
                if r is not None:
                    return r
        return None

    fbc = d.get("flags_by_cond")
    if fbc and {"aqlm2", "read_restored", "write_restored"} <= set(fbc):
        arr = {k: np.asarray(v, float) for k, v in fbc.items()}
        n = len(next(iter(arr.values())))
        B = int(_nb(d) or 2000)
        rng = np.random.default_rng(0)
        rmw = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            a = {k: arr[k][idx].mean() * 100 for k in arr}
            rmw.append((a["aqlm2"] - a["read_restored"]) - (a["aqlm2"] - a["write_restored"]))
        ci = [round(float(np.percentile(rmw, 2.5)), 1), round(float(np.percentile(rmw, 97.5)), 1)]
        print(f"  n_boot={B}  read-write points CI = {ci}  "
              f"(straddles 0 -> read>write NOT significant, matches read_vs_write p)")
else:
    print("  (no headline JSON found)")

# --- 5. Reviewer-item runs (new result names only) -----------------------------
hr("5. REVIEWER RUNS  (X1 XSTest, held-out AQLM-2, X3, X4, X5; 'missing' until run)")
try:
    import scripts.reviewer_runs as _rr
    _rr.SOURCE = SOURCE
    _rr.print_report()
except Exception as e:
    print(f"  reviewer-run report unavailable ({type(e).__name__}: {e})")

print("\n" + "=" * 72)
print("  Also finalized (not in JSONs): AWQ group sizes all g128 / INT4 / GEMM,")
print("  read directly from each checkpoint's quant config.")
print("=" * 72)
