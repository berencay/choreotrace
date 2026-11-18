"""Data pipeline (PROTOCOL.md §4): load, canonicalise, augment, standardise, resample.

Order for every model input:  canonical -> (augment, training only) -> standardise -> resample
Statistics are learned from TRAINING data only. Test data is locked until the final
configuration file is committed to git unchanged (PROTOCOL.md §7.2, D20).

Run `python -m src.pipeline` once: it caches train + val canonical features in
data/cache/ and writes the standardisation statistics to results/feature_stats.json.
"""
import json
import pickle
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from src.check_aistpp import NAME
from src.qc import stage_a
from src.representation import canonicalize, rotate_about_vertical

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "keypoints3d.zip"
SPLIT = ROOT / "splits" / "choreography_split.json"
IGNORE = ROOT / "data" / "ignore_list.txt"
QC_B = ROOT / "results" / "qc_stage_b.json"
STATS = ROOT / "results" / "feature_stats.json"
CACHE = ROOT / "data" / "cache"
FINAL_CONFIG = ROOT / "config" / "final_config.json"   # exists only after the final freeze


def qc_settings():
    """Up axis, T and rotation range, as fixed by QC stage B (single source of truth)."""
    b = json.loads(QC_B.read_text())
    return b["vertical"]["axis"], b["T"]["chosen"], b["heading"]["rotation_range_deg"]


# ---------- loading ----------

def is_committed(path):
    """True if the file is in the last commit (HEAD) exactly as it is on disk. Compares git's
    blob ids, so line-ending settings do not matter. False if the file is missing, untracked,
    changed after the commit, or if git is missing."""
    path = Path(path)
    if not path.is_file():
        return False
    def git(*args):
        return subprocess.run(["git", *args], cwd=path.parent, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return git("rev-parse", "--verify", "--quiet", f"HEAD:./{path.name}") == git("hash-object", path.name)
    except (OSError, subprocess.CalledProcessError):
        return False


def load_split(part: str):
    """Canonical features for one split: list of (name, genre, dancer, choreo, (N, 54) array)."""
    if part == "test" and not is_committed(FINAL_CONFIG):
        raise PermissionError("Test data is locked until config/final_config.json exists and is "
                              "committed unchanged (`python -m src.final freeze`, then git commit).")
    cache = CACHE / f"{part}.npz"
    if cache.exists():
        c = np.load(cache, allow_pickle=False)
        arrays = np.split(c["data"], c["offsets"][1:-1])
        return [(*meta.split("|"), a) for meta, a in zip(c["meta"], arrays)]

    up_axis, _, _ = qc_settings()
    split = json.loads(SPLIT.read_text())["assignment"]
    ignored = set(IGNORE.read_text().split())
    out = []
    with zipfile.ZipFile(ZIP) as z:
        for member in sorted(z.namelist()):
            stem = PurePosixPath(member).stem
            m = NAME.match(stem)
            if (not member.endswith(".pkl") or "__MACOSX" in member or not m
                    or stem in ignored or m.group(2) != "sBM"):
                continue
            genre, _, _, dancer, _, choreo = m.groups()
            if split[f"{genre}_{choreo}"] != part:
                continue
            with z.open(member) as f:
                x, reason = stage_a(pickle.load(f))      # trusted: official release
            if reason == "ok":
                feats, _ = canonicalize(x, up_axis)
                out.append((stem, genre, dancer, choreo, feats.astype(np.float32)))

    CACHE.mkdir(parents=True, exist_ok=True)
    lengths = [len(o[4]) for o in out]
    np.savez(cache, data=np.concatenate([o[4] for o in out]),
             offsets=np.concatenate([[0], np.cumsum(lengths)]),
             meta=np.array(["|".join(o[:4]) for o in out]))
    return out


# ---------- statistics (training only) ----------

def fit_standardisation(train):
    """Per-feature mean and std over all training frames (60 fps, canonical)."""
    allf = np.concatenate([o[4] for o in train]).astype(np.float64)
    mean, std = allf.mean(axis=0), allf.std(axis=0)
    small = std < 1e-8                                   # QC rule 10: only centre these
    std[small] = 1.0
    return mean, std, int(small.sum())


def fit_standardisation_6dp(train):
    """fit_standardisation rounded to 6 decimals, exactly the numbers stored in
    results/feature_stats.json. Every fold uses this, so fold 0 sees the same statistics
    as the v1 runs (E2) that read them from that file."""
    mean, std, n_small = fit_standardisation(train)
    mean, std = mean.round(6), std.round(6)
    assert (std > 0).all(), "a standard deviation rounds to 0"
    return mean, std, n_small


def standardise(feats, mean, std):
    return (feats - mean) / std


# ---------- time handling ----------

def resample(feats, T: int):
    """Box low-pass (width about N/T, reflect padding), then linear resampling to T frames.

    The width is made odd so the average is exactly centred: an even width would shift
    the signal by half a frame (found by test_resample_keeps_slow_motion).
    """
    n = len(feats)
    w = max(1, round(n / T))
    if w % 2 == 0:
        w += 1
    if w > 1:
        half = w // 2
        padded = np.pad(feats, ((half, half), (0, 0)), mode="reflect")
        c = np.cumsum(np.vstack([np.zeros((1, feats.shape[1])), padded]), axis=0)
        feats = (c[w:] - c[:-w]) / w                     # centred moving average, length n
    src = np.arange(n)
    dst = np.linspace(0, n - 1, T)
    return np.stack([np.interp(dst, src, feats[:, k]) for k in range(feats.shape[1])], axis=1)


def block_average(feats, k: int):
    """60 fps -> 60/k fps by averaging non-overlapping k-frame blocks (for DTW)."""
    n = (len(feats) // k) * k
    return feats[:n].reshape(-1, k, feats.shape[1]).mean(axis=1)


# ---------- augmentation (training only, canonical coordinates) ----------

def rotate_features(feats, angle_rad, up_axis: int):
    """Rotate the 17 joints and the travel vector about the vertical axis."""
    pts = feats.reshape(len(feats), 18, 3)
    return rotate_about_vertical(pts, angle_rad, up_axis).reshape(len(feats), 54)


def model_input(feats, mean, std, T, up_axis, angle_rad=0.0):
    """The exact input a learned model sees: augment -> standardise -> resample."""
    if angle_rad:
        feats = rotate_features(feats, angle_rad, up_axis)
    return resample(standardise(feats, mean, std), T)


def main():
    up_axis, T, rot = qc_settings()
    train, val = load_split("train"), load_split("val")
    mean, std, n_small = fit_standardisation_6dp(train)
    STATS.write_text(json.dumps({"source": "training sequences, canonical, 60 fps",
                                 "mean": mean.tolist(), "std": std.tolist(),
                                 "features_with_std_below_1e-8": n_small}, indent=1))
    print(f"Loaded train {len(train)}, val {len(val)} sequences (cached in data/cache/)")
    print(f"Settings from QC: up axis {up_axis}, T = {T}, rotation range ±{rot}°")
    print(f"Standardisation: {len(mean)} features, {n_small} with std < 1e-8 (only centred)")
    print(f"Example input shape: {model_input(train[0][4], mean, std, T, up_axis).shape}")
    try:
        load_split("test")
    except PermissionError as e:
        print(f"Test lock works: {e}")
    print(f"Saved {STATS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
