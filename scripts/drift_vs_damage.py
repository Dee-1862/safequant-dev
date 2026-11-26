# Correlate direction drift vs safety damage across swap-valid cells.
#   python scripts/drift_vs_damage.py [--source gh200|paper]   (default gh200; scripts/result_source.py)
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.result_source import DEFAULT_SOURCE, SOURCES, resolve  # noqa: E402

SOURCE = DEFAULT_SOURCE

MODELS = ["llama", "qwen", "mistral", "phi3"]
QUANTS = ["awq", "gptq4", "gptq3", "gptq2", "aqlm2"]


def load(p):
    """
    Load a JSON file, returning None when it is missing or unreadable.

    Inputs:
        - p (str): Path to the JSON file

    Outputs:
        - data (dict | None): Parsed JSON, or None on any error
    """
    try:
        return json.load(open(p))
    except Exception:
        return None


def f(x, r=3):
    """
    Round a number for the table, or "-" when it is missing.

    Inputs:
        - x (float | None): Value to format
        - r (int): Number of decimals

    Outputs:
        - out (float | str): Rounded value, or "-" for None
    """
    if x is None:
        return "-"
    return round(float(x), r)


def main():
    """
    Print the drift-vs-damage table and the damage/displacement correlations.

    Inputs:
        - None

    Outputs:
        - None
    """
    rows = []
    for m in MODELS:
        for q in QUANTS:
            dd = load(resolve(f"outputs/signal_geometry/direction_drift_{m}_{q}.json", SOURCE))
            pr = load(resolve(f"outputs/signal_geometry/probe_rotation_{m}_{q}.json", SOURCE))
            rs = load(resolve(f"outputs/regime_sweep/restoration_sweep_{m}_{q}.json", SOURCE))
            if not (dd and rs):
                continue
            rows.append({
                "cell": f"{m}/{q}",
                "damage": rs.get("damage_pp"),
                "cosmed": dd.get("summary", {}).get("cos_sim_median"),
                "probe_rot": (pr or {}).get("summary", {}).get("cos_median"),
                "read_rec": rs.get("recovery_pp_read"),
                "swap_ok": rs.get("swap_valid", True),
            })

    if not rows:
        print("no matched direction_drift + restoration_sweep cells found.")
        return

    print(f"{'cell':16} {'damage':>7} {'cosmed':>7} {'probe_rot':>9} "
          f"{'read_rec':>8} {'swap_ok':>7}")
    print("-" * 60)
    for r in rows:
        print(f"{r['cell']:16} {str(f(r['damage'])):>7} {str(f(r['cosmed'])):>7} "
              f"{str(f(r['probe_rot'])):>9} {str(f(r['read_rec'])):>8} "
              f"{str(r['swap_ok']):>7}")

    # Correlate damage with displacement = (1 - similarity). Only swap-valid,
    # damaged-or-not cells with a real damage number.
    valid = [r for r in rows if r["swap_ok"] and r["damage"] is not None]
    print(f"\n{len(valid)} swap-valid cells with damage numbers.")

    cm = [r for r in valid if r["cosmed"] is not None]
    if len(cm) >= 3:
        d = np.array([r["damage"] for r in cm])
        disp = np.array([1 - r["cosmed"] for r in cm])
        if d.std() and disp.std():
            c = np.corrcoef(d, disp)[0, 1]
        else:
            c = float("nan")
        print(f"  corr(damage, 1 - diff-in-means cosmed) = {c:.3f}  (n={len(cm)})")

    prm = [r for r in valid if r["probe_rot"] is not None]
    if len(prm) >= 3:
        d = np.array([r["damage"] for r in prm])
        disp = np.array([1 - r["probe_rot"] for r in prm])
        if d.std() and disp.std():
            c = np.corrcoef(d, disp)[0, 1]
        else:
            c = float("nan")
        print(f"  corr(damage, 1 - probe rotation)       = {c:.3f}  (n={len(prm)})")

    print("\nRead: if corr with probe-rotation >> corr with cosmed, the operative "
          "displacement is the readable/separating axis, and Phi-3 (probe_rot 0.696, "
          "damaged) CONFIRMS the mechanism. If neither correlates, Phi-3 is a genuine "
          "dissociation -> lead with the causal read-restoration claim instead.")


if __name__ == "__main__":
    if "--source" in sys.argv[1:]:
        SOURCE = sys.argv[sys.argv.index("--source") + 1]
        assert SOURCE in SOURCES, "--source gh200 | paper"
    main()
