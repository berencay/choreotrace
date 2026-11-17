"""Training loop checks on synthetic data (PROTOCOL.md §5, A1). Run: python -m tests.test_train"""
import numpy as np

from src.pipeline import model_input, resample, rotate_features, standardise
from src.train import FoldData, cosine_lr, is_better, run, sample_batch

rng = np.random.default_rng(0)
T, UP = 96, 1


def synthetic_dev(n_genres=10, n_choreo=7, dancers=("d01", "d02", "d03"), variations=2):
    """Development-like set: choreography k of every genre sits in fold k."""
    dev, fold = [], []
    for g in range(n_genres):
        for c in range(n_choreo):
            for d in dancers:
                for v in range(variations):
                    n = int(rng.integers(380, 720))
                    x = rng.normal(size=(n, 54)).cumsum(axis=0) * 0.05 + rng.normal(size=54)
                    dev.append((f"g{g:02d}_sBM_cAll_{d}_m{v}_ch{c:02d}", f"g{g:02d}", d, f"ch{c:02d}",
                                x.astype(np.float32)))
                    fold.append(c)
    return dev, fold


DEV, FOLD = synthetic_dev()
DATA = FoldData(DEV, FOLD, 0, T, UP)


def test_resample_first_gives_the_protocol_input():
    """canonical -> rotate -> standardise -> resample  ==  resample -> rotate -> standardise."""
    x = DEV[5][4].astype(np.float64)
    mean, std = rng.normal(size=54), rng.uniform(0.5, 2.0, size=54)
    for angle in (0.0, 0.3, -0.5):
        slow = model_input(x, mean, std, T, UP, angle)
        fast = standardise(rotate_features(resample(x, T), angle, UP), mean, std)
        assert np.abs(slow - fast).max() < 1e-9, angle


def test_fold_inputs_match_the_protocol_input():
    angle = 0.4
    fast = DATA.inputs([7], [angle])[0]
    slow = model_input(DEV[7][4].astype(np.float64), DATA.mean, DATA.std, T, UP, angle).reshape(-1)
    assert np.abs(fast - slow).max() < 1e-4                  # float32 rounding only


def test_batch_structure():
    for s in range(20):
        idx = sample_batch(DATA.tree, np.random.default_rng(s))
        assert len(idx) == 32
        meta = [DATA.meta[i] for i in idx]
        assert len({m[1] for m in meta}) == 4                 # 4 genres
        pairs = [(meta[k], meta[k + 1]) for k in range(0, 32, 2)]
        assert len({(a[1], a[3]) for a, _ in pairs}) == 16     # 16 different choreographies
        for a, b in pairs:
            assert (a[1], a[3]) == (b[1], b[3]) and a[2] != b[2]   # same choreography, other dancer
        for gname in {m[1] for m in meta}:
            assert sum(1 for a, _ in pairs if a[1] == gname) == 4


def test_validation_fold_is_never_sampled():
    val = set(DATA.val_idx.tolist())
    r = np.random.default_rng(1)
    for _ in range(200):
        assert not val.intersection(sample_batch(DATA.tree, r).tolist())


def test_small_genre_gives_all_its_choreographies():
    tree = {"gA": {f"c{k}": {"d1": [10 * k], "d2": [10 * k + 1]} for k in range(3)}}
    idx = sample_batch(tree, np.random.default_rng(0), n_genres=4, n_choreo=4)
    assert len(idx) == 6


def test_cosine_schedule():
    assert cosine_lr(1e-3, 0, 4000) == 1e-3
    assert abs(cosine_lr(1e-3, 2000, 4000) - 5e-4) < 1e-12
    assert 0 < cosine_lr(1e-3, 3999, 4000) < 1e-8


def test_tie_keeps_the_earlier_checkpoint():
    assert is_better(0.5, None) and is_better(0.51, 0.5)
    assert not is_better(0.5, 0.5)


def test_same_seed_same_run_other_seed_differs():
    quiet = lambda *_: None
    a, _ = run(DATA, "mlp", 1e-3, 0.1, 30.0, 0, 20, eval_every=10, log=quiet)
    b, _ = run(DATA, "mlp", 1e-3, 0.1, 30.0, 0, 20, eval_every=10, log=quiet)
    c, _ = run(DATA, "mlp", 1e-3, 0.1, 30.0, 1, 20, eval_every=10, log=quiet)
    assert a["curve"] == b["curve"]
    assert a["curve"] != c["curve"]
    assert a["best_step"] in (10, 20) and len(a["curve"]) == 2


def test_final_training_keeps_the_selection_schedule():
    """D16: final runs use the cosine schedule of the selection runs and stop early."""
    from src.train import cosine_lr
    res, _ = run(DATA, "mlp", 3e-4, 0.05, 0.0, 0, 20, eval_every=10, log=lambda *_: None,
                 schedule_steps=4000)
    assert res["schedule_steps"] == 4000 and res["steps"] == 20
    assert res["curve"][-1]["lr"] == round(cosine_lr(3e-4, 19, 4000), 8)   # about 3e-4, not ~0
    try:
        run(DATA, "mlp", 3e-4, 0.05, 0.0, 0, 20, schedule_steps=10, log=lambda *_: None)
        raise AssertionError("expected a failure")
    except ValueError:
        pass


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
