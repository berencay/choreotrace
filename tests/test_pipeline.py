"""Unit tests for the pipeline. Synthetic data only, no dataset needed.

Run: python -m tests.test_pipeline
"""
import numpy as np

from src.pipeline import block_average, model_input, resample, rotate_features

rng = np.random.default_rng(0)
UP = 1


def test_resample_shape_and_constant():
    x = np.full((523, 54), 3.0)
    y = resample(x, 96)
    assert y.shape == (96, 54) and np.allclose(y, 3.0), "constant signal must stay constant"


def test_resample_keeps_slow_motion():
    t = np.arange(600) / 60
    x = np.sin(2 * np.pi * 0.5 * t)[:, None].repeat(54, 1)      # slow 0.5 Hz motion
    y = resample(x, 96)
    ref = np.sin(2 * np.pi * 0.5 * np.linspace(0, 599, 96) / 60)
    err = np.abs(y[:, 0] - ref)
    assert err[2:-2].max() < 0.01, "slow motion must survive resampling (interior)"
    assert err.max() < 0.1, "edge effect of the filter must stay small"


def test_block_average():
    x = np.arange(10, dtype=float)[:, None].repeat(2, 1)
    y = block_average(x, 3)                                     # last frame dropped
    assert y.shape == (3, 2) and np.allclose(y[:, 0], [1, 4, 7])


def test_augmentation_reaches_model_input():
    """PROTOCOL.md §5: a rotated copy must change the input, 0 degrees must not."""
    feats = rng.normal(size=(600, 54))
    mean, std = feats.mean(0), feats.std(0)
    base = model_input(feats, mean, std, 96, UP)
    same = model_input(feats, mean, std, 96, UP, angle_rad=0.0)
    turned = model_input(feats, mean, std, 96, UP, angle_rad=np.radians(20))
    assert np.array_equal(base, same), "0 degrees must give an identical input"
    assert not np.allclose(base, turned), "rotation must change the input"


def test_rotation_keeps_vertical_and_lengths():
    feats = rng.normal(size=(50, 54))
    r = rotate_features(feats, np.radians(30), UP).reshape(50, 18, 3)
    p = feats.reshape(50, 18, 3)
    assert np.allclose(r[..., UP], p[..., UP]), "height must not change"
    assert np.allclose(np.linalg.norm(r, axis=2), np.linalg.norm(p, axis=2)), "lengths kept"


def test_rounded_stats_survive_the_json_file():
    """Fold 0 must use exactly the numbers that feature_stats.json stores (E2 check)."""
    import json
    from src.pipeline import fit_standardisation_6dp
    rng = np.random.default_rng(3)
    train = [("n", "g", "d", "c", rng.normal(2.0, 3.0, size=(50, 54)).astype(np.float32))]
    mean, std, _ = fit_standardisation_6dp(train)
    back = json.loads(json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
    assert np.array_equal(np.array(back["mean"]), mean) and np.array_equal(np.array(back["std"]), std)


def test_test_data_needs_a_committed_final_config():
    """D20: the file must exist AND be in the last commit unchanged."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    import src.pipeline as P
    if shutil.which("git") is None:
        print("  (git not found: skipped)")
        return
    tmp = Path(tempfile.mkdtemp())
    saved = (P.FINAL_CONFIG, P.CACHE)
    P.FINAL_CONFIG, P.CACHE = tmp / "config" / "final_config.json", tmp / "cache"
    git = lambda *a: subprocess.run(["git", *a], cwd=tmp, check=True, capture_output=True)

    def locked():
        try:
            P.load_split("test")
        except PermissionError:
            return True
        return False

    try:
        P.CACHE.mkdir()
        np.savez(P.CACHE / "test.npz", data=np.zeros((5, 54), np.float32),
                 offsets=np.array([0, 2, 5]), meta=np.array(["a|g|d|c", "b|g|d|c"]))
        assert locked()                                         # no file, not a repository
        P.FINAL_CONFIG.parent.mkdir()
        P.FINAL_CONFIG.write_text('{"frozen": true}')
        assert locked()                                         # file exists, not a repository
        git("init", "-q")
        assert locked()                                         # untracked
        git("add", "config/final_config.json")
        assert locked()                                         # staged but not committed
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "freeze")
        assert not locked() and len(P.load_split("test")) == 2  # committed: unlocked
        P.FINAL_CONFIG.write_text('{"frozen": false}')
        assert locked()                                         # changed after the commit
    finally:
        P.FINAL_CONFIG, P.CACHE = saved
        shutil.rmtree(tmp)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
