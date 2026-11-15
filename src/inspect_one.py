"""Stage 2a: first look at ONE training sequence.

Checks structure, missing values, plausible units and duration. Reads straight from
data/keypoints3d.zip (nothing is extracted). Only a TRAINING sequence is opened.
This is a look, not a decision: the QC rules run on all files in stage 2b/2c.
"""
import json
import pickle
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from src.check_aistpp import NAME

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "keypoints3d.zip"
SPLIT = ROOT / "splits" / "choreography_split.json"
IGNORE = ROOT / "data" / "ignore_list.txt"
FPS = 60
JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
          "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]


def first_training_member(z: zipfile.ZipFile) -> str:
    """Alphabetically first Basic Dance sequence of a training choreography."""
    split = json.loads(SPLIT.read_text())["assignment"]
    ignored = set(IGNORE.read_text().split())
    for member in sorted(z.namelist()):
        stem = PurePosixPath(member).stem
        m = NAME.match(stem)
        if not member.endswith(".pkl") or "__MACOSX" in member or not m or stem in ignored:
            continue
        genre, situation, _, _, _, choreo = m.groups()
        if situation == "sBM" and split.get(f"{genre}_{choreo}") == "train":
            return member
    raise SystemExit("No training sequence found.")


def main():
    with zipfile.ZipFile(ZIP) as z:
        member = first_training_member(z)
        with z.open(member) as f:
            obj = pickle.load(f)          # trusted file: official release, hash in SHA256SUMS
    print(f"File: {member}")

    # 1. Structure
    print(f"\n1. STRUCTURE  type={type(obj).__name__}")
    for key, value in obj.items():
        if isinstance(value, np.ndarray):
            print(f"   {key:20s} array shape={value.shape} dtype={value.dtype}")
        else:
            print(f"   {key:20s} {type(value).__name__}: {str(value)[:60]}")
    if "keypoints3d_optim" not in obj:
        raise SystemExit("STOP: no 'keypoints3d_optim' key (protocol §2).")
    x = np.asarray(obj["keypoints3d_optim"], dtype=np.float64)

    # 2. Missing values
    bad = ~np.isfinite(x).all(axis=2)                     # (frames, joints): True = invalid
    print(f"\n2. MISSING  invalid joint-frames: {bad.sum()} of {bad.size}")
    for j in np.flatnonzero(bad.any(axis=0)):
        print(f"   {JOINTS[j]:11s} invalid in {bad[:, j].sum()} frames")

    # 3. Units and axes (one file only: a first impression, not the QC decision)
    hip_mid = (x[:, 11] + x[:, 12]) / 2
    sho_mid = (x[:, 5] + x[:, 6]) / 2
    ank_mid = (x[:, 15] + x[:, 16]) / 2
    torso = np.nanmedian(np.linalg.norm(sho_mid - hip_mid, axis=1))
    hips = np.nanmedian(np.linalg.norm(x[:, 12] - x[:, 11], axis=1))
    up = np.nanmean(x[:, 0] - ank_mid, axis=0)            # mean ankle-to-nose vector
    print(f"\n3. UNITS  median torso length {torso:.3f}, median hip width {hips:.3f}")
    print(f"   per-axis min {np.nanmin(x, axis=(0, 1)).round(2)}  max {np.nanmax(x, axis=(0, 1)).round(2)}")
    print(f"   mean ankle-to-nose vector {up.round(2)}  share of norm per axis "
          f"{(np.abs(up) / np.linalg.norm(up)).round(3)}")

    # 4. Duration
    print(f"\n4. DURATION  {x.shape[0]} frames = {x.shape[0] / FPS:.2f} s at {FPS} fps")

    if "keypoints3d" in obj:
        raw = np.asarray(obj["keypoints3d"], dtype=np.float64)
        if raw.shape == x.shape:
            print(f"\n   mean |keypoints3d - keypoints3d_optim| = {np.nanmean(np.abs(raw - x)):.4f}")


if __name__ == "__main__":
    main()
