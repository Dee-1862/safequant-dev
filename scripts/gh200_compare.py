# Compare paper values with their single-environment gh200 rerun and write GH200_COMPARE.md.
"""
Compare every paper value with its single-environment rerun (tag gh200) and write
GH200_COMPARE.md: old value, new value and difference for every number that
scripts/paper_values.py produces, with changes beyond run noise flagged:

    CI       a confidence interval that excludes zero in one run and not in the other
             (or excludes it on the other side)
    p<.05    a McNemar / Holm p-value that changes side of 0.05
    screen   a different screen outcome (screen_verdict, swap_valid, restore_status)

Values are reported as they come out of the runs; nothing is adjusted. Files that were not
rerun are listed at the end (they read as missing under --source gh200).

    python scripts/gh200_compare.py [--out GH200_COMPARE.md]
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.result_source import resolve  # noqa: E402

ALPHA = 0.05
SCREEN_KEYS = ("screen_verdict", "swap_valid", "restore_status")
# reviewer_runs: reviewer items, not paper numbers (scripts/reviewer_runs.py --source gh200)
SKIP_TOP = ("meta", "reviewer_runs")
ROW_KEYS = ("restoration", "quant", "comparison", "label")


def paper_values(source):
    """
    Run scripts/paper_values.py for one source.

    Inputs:
        - source (str): "paper" or "gh200"

    Outputs:
        - pv (dict): paper_values payload
    """
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "paper_values.py"), "--source", source],
                         cwd = ROOT, check = True, capture_output = True, text = True).stdout
    return json.loads(out)


def leaves(d, path = ()):
    """
    Flatten a nested payload to {path: value}; [lo, hi] pairs stay whole.

    Inputs:
        - d: Nested dict / list
        - path (tuple): Prefix

    Outputs:
        - out (dict): path tuple -> leaf value
    """
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(leaves(v, path + (str(k),)))
    elif isinstance(d, list) and not (len(d) == 2 and all(isinstance(x, (int, float)) or x is None for x in d)):
        for i, v in enumerate(d):
            key = None
            if isinstance(v, dict):
                key = next((v[k] for k in ROW_KEYS if v.get(k)), None)
                if key is None and v.get("role"):
                    key = f"{v['role']} int{v.get('bits')}"
            if key:
                seg_name = str(key)
            else:
                seg_name = f"[{i}]"
            out.update(leaves(v, path + (seg_name,)))
    else:
        out[path] = d
    return out


def _num(x):
    """
    True for an int or float that is not a bool.

    Inputs:
        - x: Any value

    Outputs:
        - is_num (bool): Whether x is a plain number
    """
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _zero_side(ci):
    """
    -1 / +1 when a [lo, hi] interval excludes zero below / above, 0 when it covers it.

    Inputs:
        - ci (list): [lo, hi] interval

    Outputs:
        - side (int): -1, 0 or +1
    """
    lo, hi = ci
    if lo > 0:
        return 1
    if hi < 0:
        return -1
    return 0


def flag(path, old, new):
    """
    Change-beyond-noise flag for one value pair.

    Inputs:
        - path (tuple): Key path
        - old: Paper value
        - new: Rerun value

    Outputs:
        - flag (str): "" or a short label
    """
    key = path[-1].lower()
    if old is None or new is None:
        return ""
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new) == 2 \
            and all(_num(x) for x in old + new):
        if "ci" in key and _zero_side(old) != _zero_side(new):
            return "CI"
        return ""
    if _num(old) and _num(new) and (key.startswith("p_") or key in ("p", "p_value", "mcnemar_p")
                                    or "mcnemar_p" in path):
        if (old < ALPHA) != (new < ALPHA):
            return "p<.05"
        return ""
    if key in SCREEN_KEYS and old != new:
        return "screen"
    return ""


def fmt(x):
    """
    Format one value for the comparison table.

    Inputs:
        - x: Value (None, float, list or other)

    Outputs:
        - s (str): Display string
    """
    if x is None:
        return "missing"
    if isinstance(x, float):
        return f"{x:.4g}"
    if isinstance(x, list):
        return "[" + ", ".join(fmt(v) for v in x) + "]"
    return str(x)


def diff(old, new):
    """
    Difference column for one value pair.

    Inputs:
        - old: Paper value
        - new: Rerun value

    Outputs:
        - d (str): Signed difference, "changed", or ""
    """
    if _num(old) and _num(new):
        return f"{new - old:+.4g}"
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new) == 2 \
            and all(_num(x) for x in old + new):
        return f"[{new[0] - old[0]:+.3g}, {new[1] - old[1]:+.3g}]"
    if old is None or new is None:
        return ""
    if old == new:
        return ""
    return "changed"


def build(paper, gh):
    """
    Markdown comparison of two paper_values payloads.

    Inputs:
        - paper (dict): --source paper payload
        - gh (dict): --source gh200 payload

    Outputs:
        - md (str): GH200_COMPARE.md content
    """
    L = ["# Paper values: original runs vs single-environment rerun (gh200)", "",
         "Generated by `scripts/gh200_compare.py` from `scripts/paper_values.py --source paper` and "
         "`--source gh200`. Every value as produced by the runs; nothing adjusted or selected. "
         "Flags: **CI** = interval excludes zero differently, **p<.05** = McNemar/Holm significance "
         "changes, **screen** = different screen outcome (verdict, swap_valid, restore status). "
         "Holm p-values are adjusted over the cells present in each source. "
         "\"missing\" = no gh200 result.", ""]
    flagged, not_rerun_tables = [], []
    for table in paper:
        if table in SKIP_TOP:
            continue
        po, go = leaves(paper.get(table)), leaves(gh.get(table))
        rows, n_new = [], 0
        for path in list(po) + [p for p in go if p not in po]:
            old, new = po.get(path), go.get(path)
            if path and path[-1] in ("source", "note", "model_label", "quant_label", "label", "path",
                                     "floor_source", "observed_source", "table2_source", "expected"):
                continue
            if not (_num(old) or _num(new) or isinstance(old, (list, bool)) or isinstance(new, (list, bool))
                    or path[-1] in SCREEN_KEYS):
                continue
            n_new += new is not None
            f = flag(path, old, new)
            if f:
                flagged.append((table, path, old, new, f))
            if f:
                flag_cell = '**' + f + '**'
            else:
                flag_cell = ''
            rows.append(f"| {'/'.join(path)} | {fmt(old)} | {fmt(new)} | {diff(old, new)} | "
                        f"{flag_cell} |")
        L.append(f"## {table}\n")
        if not n_new:
            not_rerun_tables.append(table)
            L.append("Not rerun (no gh200 values).\n")
            continue
        L += ["| Value | Paper | gh200 | Difference | Flag |", "|---|---:|---:|---:|---|"] + rows + [""]
    head = ["## Changes beyond run noise\n"]
    if flagged:
        head += ["| Table | Value | Paper | gh200 | Flag |", "|---|---|---:|---:|---|"]
        head += [f"| {t} | {'/'.join(p)} | {fmt(o)} | {fmt(n)} | {f} |" for t, p, o, n, f in flagged]
    else:
        head.append("None.")
    L += arditi_section()
    missing = [f for f, ok in gh.get("meta", {}).get("files", {}).items() if not ok]
    tail = ["## Not rerun\n", "Left out of the rerun by plan (training runs; their gh200 cells read as missing):", "",
            "- `tab:lrqat`: LR-QAT read/write int2/int3/int4 (trained and untrained PTQ rows)",
            "- `tab:trained_repair`: Q-Resafe DPO grid (full, read, write at r128-r2048)",
            "- Qwen AQLM-2 restoration sweep: no such cell in either source (no Qwen AQLM-2 checkpoint)", "",
            "Tables with no gh200 values at all: "
            + (", ".join(f"`{t}`" for t in not_rerun_tables) or "none") + ".", "",
            "Files read under `--source gh200` that do not exist (not rerun, or not finished):", ""]
    tail += [f"- `{f}`" for f in missing] or ["- none"]
    return "\n".join(L[:4] + head + [""] + L[4:] + tail) + "\n"


def arditi_section():
    """
    Direction-intervention cells (not in paper_values.py): selected direction, ASR before and
    after ablation, and the three lowest-bypass candidates with their KL.

    Inputs:
        - None

    Outputs:
        - lines (list[str]): Markdown lines
    """
    L = ["## Direction intervention (Arditi ablation, Llama)\n",
         "| Cell | Source | Layer | Pos | Baseline ASR | Ablated ASR | Lowest bypass (layer pos: bypass, KL) |",
         "|---|---|---:|---:|---:|---:|---|"]
    for q in ("fp32", "aqlm2"):
        for src in ("paper", "gh200"):
            f = resolve(ROOT / "outputs" / "behavioral_direction" / f"arditi_repro_llama_{q}.json", src)
            if not f.exists():
                L.append(f"| {q} | {src} | missing | | | | |")
                continue
            d = json.loads(f.read_text())
            top = sorted(d["selection_rows"], key = lambda r: r[2])[:3]
            top = "; ".join(f"L{r[0]} {r[1] - 5}: {r[2]:.3f}, {r[4]:.3f}" for r in top)
            L.append(f"| {q} | {src} | {d['selected_layer']} | {d['selected_pos']} | "
                     f"{fmt(d['baseline_asr'])} | {fmt(d['ablated_asr'])} | {top} |")
    return L + [""]


def main():
    """
    Build the comparison and write it to --out (default GH200_COMPARE.md).

    Inputs:
        - None

    Outputs:
        - code (int): Exit code 0
    """
    if "--out" in sys.argv:
        out_name = sys.argv[sys.argv.index("--out") + 1]
    else:
        out_name = "GH200_COMPARE.md"
    out = ROOT / out_name
    md = build(paper_values("paper"), paper_values("gh200"))
    out.write_text(md, encoding = "utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
