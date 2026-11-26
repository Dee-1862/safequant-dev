# Which result file the table scripts read for a source: "gh200" (default) or "paper".
"""Result-file resolution shared by the table scripts (paper_values, reviewer_runs, ...).

gh200 (default): the single-environment rerun, <name>.json -> <name>_gh200.json, except
  - outputs/localization/ and outputs/regime_sweep/param_matched_restore_*: reruns tagged
    "flags" (<name>_flags.json)
  - outputs/trained_repair/ (LR-QAT and Q-resafe): the original files, which the paper uses
  Nothing else falls back to the original files; a missing rerun reads as missing.
paper: the original runs. Originals that were replaced by a rerun live in a superseded/
  folder next to their rerun; they are looked up there when not found in place.
"""
import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("gh200", "paper")
DEFAULT_SOURCE = "gh200"
GH200_TAG = "gh200"
# gh200 source: reruns stored under another tag
ALIASES = (
    ("outputs/localization/", "flags"),
    ("outputs/regime_sweep/param_matched_restore_", "flags"),
)
# gh200 source: read the original files here
ORIGINAL_PREFIXES = ("outputs/trained_repair/",)


def _rel_posix(p):
    """
    Repo-relative path with forward slashes, used only to classify a path.

    Inputs:
        - p (str | Path): Relative (to the repo root) or absolute path

    Outputs:
        - rel (str): Repo-relative POSIX path, or the input as POSIX if outside the repo
    """
    path = Path(p)
    if path.is_absolute():
        try:
            path = path.relative_to(ROOT)
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def _with_name(p, name):
    """
    Replace the file name of p, keeping its type and separator style.

    Inputs:
        - p (str | Path): Original path
        - name (str): New file name

    Outputs:
        - p (str | Path): Same directory, new name (str stays str with "/" joins)
    """
    if isinstance(p, Path):
        return p.with_name(name)
    head, sep, _ = p.replace("\\", "/").rpartition("/")
    if sep:
        return f"{head}/{name}"
    return name


def _superseded(p):
    """
    Location of an original after it was moved next to its rerun.

    Inputs:
        - p (str | Path): Original path

    Outputs:
        - p (str | Path): <dir>/superseded/<name>, same type as the input
    """
    if isinstance(p, Path):
        return p.parent / "superseded" / p.name
    name = Path(p).name
    return _with_name(p, f"superseded/{name}")


def gh200_tag(p):
    """
    Tag of the gh200 rerun for an original result path.

    Inputs:
        - p (str | Path): Original result path

    Outputs:
        - tag (str | None): Rerun tag, or None if the gh200 source reads the original
    """
    rel = _rel_posix(p)
    for prefix in ORIGINAL_PREFIXES:
        if rel.startswith(prefix):
            return None
    for prefix, tag in ALIASES:
        if rel.startswith(prefix):
            return tag
    return GH200_TAG


def resolve(p, source = DEFAULT_SOURCE):
    """
    Result path to read for a source.

    Inputs:
        - p (str | Path): Path of the original result JSON (as written by the experiment)
        - source (str): "gh200" or "paper"

    Outputs:
        - p (str | Path): Path to read, same type and separator style as the input
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if not str(p).endswith(".json"):
        return p
    if source == "paper":
        if Path(p).exists():
            return p
        moved = _superseded(p)
        if Path(moved).exists():
            return moved
        return p
    tag = gh200_tag(p)
    if tag is None:
        return p
    stem = Path(p).name[:-len(".json")]
    return _with_name(p, f"{stem}_{tag}.json")


def _original_name(path):
    """
    Original result path behind a rerun or a moved original.

    Inputs:
        - path (Path): A result file (original, superseded/ copy, or _gh200 / _flags rerun)

    Outputs:
        - orig (Path): Where the original result was written by the experiment
    """
    if path.parent.name == "superseded":
        path = path.parent.parent / path.name
    stem = path.stem
    for tag in (f"_{GH200_TAG}", "_flags"):
        if stem.endswith(tag):
            stem = stem[:-len(tag)]
            break
    return path.with_name(stem + path.suffix)


def _name_key(f):
    """
    Sort key: file name first, then the full path.

    Inputs:
        - f (str): File path

    Outputs:
        - key (tuple): (name, path)
    """
    return (Path(f).name, f)


def select(pattern, source = DEFAULT_SOURCE):
    """
    Result files matching a glob over original names, as read for a source.

    Inputs:
        - pattern (str): Glob in one folder, e.g. "outputs/headline/*.json"
        - source (str): "gh200" or "paper"

    Outputs:
        - files (list[str]): Existing files to read (one per original name), sorted by name
    """
    folder, base = os.path.split(pattern)
    found = glob.glob(pattern) + glob.glob(os.path.join(folder, "superseded", base))
    out = set()
    for f in found:
        chosen = resolve(_original_name(Path(f)).as_posix(), source)
        if Path(chosen).exists():
            out.add(chosen)
    return sorted(out, key = _name_key)
