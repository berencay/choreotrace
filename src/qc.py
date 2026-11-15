"""Stage 2b: quality control, stage A (PROTOCOL.md §3, rules 1-4).

Runs on every Basic Dance sequence of every split, reading straight from
data/keypoints3d.zip. For validation and test it produces COUNTS ONLY: no features,
embeddings or distances. This module is the only place allowed to open test files before
the final configuration is committed (PROTOCOL.md §7.2).

Output: results/qc_stage_a.json
"""
import json
import pickle
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from src.check_aistpp import NAME

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "keypoints3d.zip"
SPLIT = ROOT / "splits" / "choreography_split.json"
IGNORE = ROOT / "data" / "ignore_list.txt"
OUT = ROOT / "results" / "qc_stage_a.json"

MIN_FRAMES = 120        # rule 1 and 3: 2 s at 60 fps
MAX_TRIM_SHARE = 0.10   # rule 3
MAX_GAP = 30            # rule 4: 0.5 s
MAX_INVALID_SHARE = 0.10  # rule 4


def stage_a(obj):
    """Apply rules 1-4 to one loaded file. Returns (clean array or None, reason)."""
    # Rule 1: structure
    if not isinstance(obj, dict) or "keypoints3d_optim" not in obj:
        return None, "1_structure"
    x = np.asarray(obj["keypoints3d_optim"], dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (17, 3) or x.shape[0] < MIN_FRAMES:
        return None, "1_structure"
    valid = np.isfinite(x).all(axis=2)                       # (frames, joints)

    # Rule 2: a joint invalid in every frame
    if (~valid).all(axis=0).any():
        return None, "2_joint_missing_throughout"

    # Rule 3: trim leading/trailing frames where any joint is invalid
    frame_ok = valid.all(axis=1)
    if not frame_ok.any():
        return None, "3_start_end"
    first = int(np.argmax(frame_ok))
    last = len(frame_ok) - 1 - int(np.argmax(frame_ok[::-1]))
    kept = last - first + 1
    if (len(frame_ok) - kept) > MAX_TRIM_SHARE * len(frame_ok) or kept < MIN_FRAMES:
        return None, "3_start_end"
    x, valid = x[first:last + 1].copy(), valid[first:last + 1]

    # Rule 4: interior gaps
    if (~valid).sum() > MAX_INVALID_SHARE * valid.size:
        return None, "4_too_many_invalid"
    t = np.arange(len(x))
    for j in range(17):
        bad = ~valid[:, j]
        if not bad.any():
            continue
        # longest run of consecutive invalid frames
        edges = np.diff(np.concatenate([[0], bad.astype(int), [0]]))
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        if runs.max() > MAX_GAP:
            return None, "4_long_gap"
        for k in range(3):
            x[bad, j, k] = np.interp(t[bad], t[~bad], x[~bad, j, k])
    return x, "ok"


def main():
    split = json.loads(SPLIT.read_text())["assignment"]
    ignored = set(IGNORE.read_text().split())
    counts = {p: Counter() for p in ("train", "val", "test")}
    excluded = {p: [] for p in counts}
    train_frames = {}                                        # name -> frames, training only

    with zipfile.ZipFile(ZIP) as z:
        members = sorted(m for m in z.namelist()
                         if m.endswith(".pkl") and "__MACOSX" not in m)
        for member in members:
            stem = PurePosixPath(member).stem
            m = NAME.match(stem)
            if not m or stem in ignored or m.group(2) != "sBM":
                continue
            part = split[f"{m.group(1)}_{m.group(6)}"]
            with z.open(member) as f:
                obj = pickle.load(f)                         # trusted: official release, SHA256SUMS
            x, reason = stage_a(obj)
            counts[part][reason] += 1
            if reason != "ok":
                excluded[part].append([stem, reason])
            elif part == "train":
                train_frames[stem] = int(x.shape[0])

    report = {
        "counts": {p: dict(c) for p, c in counts.items()},
        "excluded": excluded,
        "train_frames": train_frames,
        "note": "Validation and test: counts and excluded names only.",
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))

    print("QC stage A (sBM, after ignore list)")
    for p in ("train", "val", "test"):
        c = counts[p]
        print(f"  {p:5s} checked {sum(c.values()):4d}  ok {c['ok']:4d}  excluded "
              f"{sum(c.values()) - c['ok']:3d}  {dict((k, v) for k, v in c.items() if k != 'ok')}")
    n_excl = sum(len(v) for v in excluded.values())
    print("No exclusions: the feasibility results stand unchanged." if n_excl == 0 else
          f"{n_excl} exclusions: feasibility must be re-checked (PROTOCOL.md §3, rule 13).")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
