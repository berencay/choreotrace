"""DTW verification on synthetic data (PROTOCOL.md §5). Run: python -m tests.test_dtw"""
import numpy as np

from src.dtw import band_radius, dtw, dtw_reference, path_exists

rng = np.random.default_rng(0)
col = lambda *v: np.array(v, dtype=float)[:, None]      # 1-feature sequence


def test_identical_is_zero():
    a = rng.normal(size=(40, 54))
    assert dtw(a, a) == 0.0


def test_time_stretched_copy_is_zero():
    a = rng.normal(size=(30, 54))
    assert dtw(a, np.repeat(a, 2, axis=0)) == 0.0, "every frame repeated -> warping absorbs it"


def test_hand_computed_3x2():
    # D table worked out by hand: optimal total cost 1, weight n + m = 5
    assert np.isclose(dtw(col(0, 1, 2), col(0, 2)), 1 / 5)


def test_hand_computed_3x4():
    # D table worked out by hand: optimal total cost 4, weight n + m = 7
    assert np.isclose(dtw(col(0, 1, 2), col(1, 0, 1, 3)), 4 / 7)


def test_symmetric():
    a, b = rng.normal(size=(25, 54)), rng.normal(size=(33, 54))
    assert np.isclose(dtw(a, b), dtw(b, a))


def test_fast_matches_reference():
    for _ in range(5):
        a, b = rng.normal(size=(20, 54)), rng.normal(size=(27, 54))
        assert abs(dtw(a, b) - dtw_reference(a, b)) < 1e-9
        assert abs(dtw(a, b, 3.0) - dtw_reference(a, b, 3.0)) < 1e-9


def test_wide_band_equals_unconstrained():
    a, b = rng.normal(size=(20, 54)), rng.normal(size=(27, 54))
    assert np.isclose(dtw(a, b, 1000.0), dtw(a, b))


def test_shifted_beat_beats_framewise():
    """A late step: DTW should find it closer than frame-by-frame comparison."""
    t = np.linspace(0, 4 * np.pi, 120)
    a = np.sin(t)[:, None]
    b = np.sin(np.concatenate([t[:60], np.repeat(t[60], 6), t[60:-6]]))[:, None]   # pause of 6 frames
    framewise = np.abs(a - b).mean()
    assert dtw(a, b) < framewise


def test_narrowest_window_always_has_a_path():
    """Amendment A1, E2c: the 5% window must give a valid path for every pair of lengths.
    Real sequences are about 127-240 frames at 20 fps; 60-300 covers them with margin."""
    for n in range(60, 301):
        for m in range(60, 301):
            assert path_exists(n, m, band_radius(n, m, 0.05)), (n, m)


def test_narrow_window_distance_is_finite_for_extreme_lengths():
    for n, m in [(60, 300), (300, 60), (127, 240), (240, 127), (150, 151)]:
        a, b = rng.normal(size=(n, 54)), rng.normal(size=(m, 54))
        for share in (0.05, 0.10, 0.20):
            assert np.isfinite(dtw(a, b, band_radius(n, m, share))), (n, m, share)


def test_path_check_agrees_with_dtw():
    """path_exists must say exactly when dtw() returns a finite distance."""
    for n in range(2, 30, 3):
        for m in range(2, 45, 4):
            a, b = rng.normal(size=(n, 3)), rng.normal(size=(m, 3))
            for r in (0.0, 0.3, 0.5, 1.0, 2.0, 4.0):
                assert path_exists(n, m, r) == bool(np.isfinite(dtw(a, b, r))), (n, m, r)


def test_path_check_catches_a_too_narrow_band():
    assert not path_exists(60, 300, 0.5)      # slope about 5 needs radius of at least 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
