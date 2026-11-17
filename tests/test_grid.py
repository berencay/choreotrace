"""Model-selection rules and run bookkeeping, on synthetic results (no training).

Run: python -m tests.test_grid
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import src.grid as G
import src.train as T

PROV = {"git_commit": "c" * 40, "git_dirty": False, "code_sha256": "a" * 64,
        "folds_sha256": "f" * 64, "qc_stage_b_sha256": "q" * 64, "data_train_sha256": "t" * 64,
        "data_val_sha256": "v" * 64, "python": "3", "numpy": "2", "machine": "test"}

# ---------- decision rules ----------


def test_rank_by_mean_then_ties():
    scores = {(3e-3, 0.2): 0.5, (1e-3, 0.2): 0.5, (1e-3, 0.05): 0.5, (1e-3, 0.1): 0.5, (3e-4, 0.1): 0.4}
    assert G.rank(scores) == [(1e-3, 0.1), (1e-3, 0.05), (1e-3, 0.2), (3e-3, 0.2), (3e-4, 0.1)]


def test_budget_check_needs_four_folds_after_90_percent():
    assert G.budget_check([3700, 3800, 3900, 4000, 100, 100, 100], 4000) == (4, True)
    assert G.budget_check([3700, 3800, 3900, 3600, 100, 100, 100], 4000) == (3, False)  # 3600 is not late


def test_final_steps_is_the_median():
    assert G.final_steps([1000, 1200, 3000, 900, 1100, 1300, 2000]) == 1200
    assert G.final_steps([5000, 5200, 5400, 5600, 5800, 6000, 6200]) == 5600


def test_grid_edge():
    assert G.grid_edge((1e-3, 0.1)) == []
    assert G.grid_edge((3e-3, 0.05)) == ["lr", "tau"]


def test_e1_rule():
    base = np.full(7, 0.5)
    steady = base + np.array([0.02, 0.03, 0.025, 0.02, 0.03, 0.022, 0.028])   # qualifies
    noisy = base + np.array([0.08, -0.05, 0.06, -0.04, 0.07, -0.03, 0.05])     # mean > 0, < 2 SE
    worse = base - 0.01
    assert G.e1_decision(base, {15.0: steady, 30.0: noisy})[0] == 15.0
    assert G.e1_decision(base, {15.0: noisy, 30.0: worse})[0] == 0.0
    bigger = base + np.array([0.04, 0.05, 0.045, 0.04, 0.05, 0.042, 0.048])
    assert G.e1_decision(base, {15.0: steady, 30.0: bigger})[0] == 30.0     # both: larger mean


# ---------- saving and reuse ----------


def test_atomic_write_never_leaves_a_partial_file():
    d = Path(tempfile.mkdtemp())
    path = d / "x.json"
    T.atomic_write_json(path, {"a": 1})
    try:
        T.atomic_write_json(path, {"a": object()})                 # cannot be serialised
        raise AssertionError("expected a failure")
    except TypeError:
        pass
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in d.iterdir()] == ["x.json"]           # no temporary file left
    shutil.rmtree(d)


def test_uncommitted_or_missing_git_is_refused():
    for bad in ({**PROV, "git_dirty": True}, {**PROV, "git_commit": None}):
        try:
            T.require_committed(bad)
            raise AssertionError("expected a refusal")
        except SystemExit:
            pass
    T.require_committed(PROV)


def test_metrics_keep_full_precision():
    per_query = {"hit1": np.array([1.0, 0.0, 0.0]), "hit5": np.array([1.0, 1.0, 0.0]),
                 "ap": np.array([0.54004, 0.54003, 0.54004]), "floor_genre": np.array([0.1, 0.2, 0.3])}
    m = T.full_metrics(per_query)
    assert m["Hit@1"] == 1 / 3 and m["mAP"] == float(np.mean([0.54004, 0.54003, 0.54004]))


def test_cache_hash_follows_content_not_file_bytes():
    import time
    tmp = Path(tempfile.mkdtemp())
    saved = T.CACHE
    T.CACHE = tmp
    try:
        data, offsets = np.arange(12, dtype=np.float32).reshape(4, 3), np.array([0, 2, 4])
        meta = np.array(["a|g|d1|c", "b|g|d2|c"])
        np.savez(tmp / "train.npz", data=data, offsets=offsets, meta=meta)
        h1 = T.cache_sha256("train")
        time.sleep(2)                                           # zip timestamps differ
        np.savez(tmp / "train.npz", data=data, offsets=offsets, meta=meta)
        assert T.cache_sha256("train") == h1                   # same content, same hash
        data2 = data.copy()
        data2[1, 1] += 1e-3
        np.savez(tmp / "train.npz", data=data2, offsets=offsets, meta=meta)
        assert T.cache_sha256("train") != h1                   # one feature value changed
        np.savez(tmp / "train.npz", data=data, offsets=offsets, meta=np.array(["a|g|d1|c", "b|g|d3|c"]))
        assert T.cache_sha256("train") != h1                   # one name changed
        try:
            T.cache_sha256("val")
            raise AssertionError("expected a failure")
        except SystemExit as e:
            assert "missing" in str(e)
    finally:
        T.CACHE = saved
        shutil.rmtree(tmp)


def test_git_state_and_code_hash_on_a_scratch_repository():
    import subprocess
    if shutil.which("git") is None:
        print("  (git not found: skipped)")
        return
    tmp = Path(tempfile.mkdtemp())
    saved_root = T.ROOT
    T.ROOT = tmp
    try:
        assert T.git_state() == (None, None)                  # not a repository
        (tmp / "src").mkdir()
        (tmp / "splits").mkdir()
        (tmp / "src" / "a.py").write_text("x = 1\n")
        (tmp / "splits" / "f.json").write_text("{}")
        git = lambda *a: subprocess.run(["git", *a], cwd=tmp, check=True, capture_output=True)
        git("init", "-q")
        git("add", "-A")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
        sha, dirty = T.git_state()
        assert len(sha) == 40 and dirty is False
        h1 = T.code_sha256()
        (tmp / "src" / "a.py").write_text("x = 2\n")             # uncommitted code change
        assert T.git_state()[1] is True and T.code_sha256() != h1
        (tmp / "src" / "a.py").write_text("x = 1\n")
        assert T.git_state()[1] is False and T.code_sha256() == h1
        (tmp / "src" / "new.py").write_text("")                 # untracked file also counts
        assert T.git_state()[1] is True
    finally:
        T.ROOT = saved_root
        shutil.rmtree(tmp)


# ---------- the whole selection on synthetic results ----------

A, B = (1e-3, 0.1), (3e-3, 0.05)
STEADY = np.array([0.02, 0.03, 0.025, 0.02, 0.03, 0.022, 0.028])
NOISY = np.array([0.08, -0.05, 0.06, -0.04, 0.07, -0.03, 0.05])
CALLS = []
CLOSE = False


def fake_run(fold, model, lr, tau, rot, seed, steps, log=print):
    """Stands in for training: a fixed result for every setting, data = fold number."""
    CALLS.append((fold, lr, tau, rot, seed, steps))
    if CLOSE:                       # two configurations equal to 4 decimals, no fold noise
        base = {(3e-3, 0.2): 0.600040, (3e-4, 0.2): 0.600035}.get((lr, tau), 0.5)
        return ({"model": model, "lr": lr, "tau": tau, "rotation_deg": rot, "seed": seed,
                 "steps": steps, "best_step": 2000, "best_mAP": base, "best": {"Hit@1": base},
                 "curve": []}, None)
    base, best_step = 0.40 + 0.001 * fold, 1000
    if steps == 4000 and rot == 30.0:
        if seed == 0:
            base = {A: 0.60, B: 0.59}.get((lr, tau), 0.40) + 0.001 * fold
            best_step = 3800 if ((lr, tau) == B and fold < 4) else 2000
        else:
            base = {A: 0.55, B: 0.62}[(lr, tau)] + 0.001 * fold
    if steps == 8000:
        best_step = 5000 + 200 * fold
        base = 0.50 + 0.001 * fold + {0.0: 0.0, 15.0: STEADY[fold], 30.0: NOISY[fold]}[rot]
    res = {"model": model, "lr": lr, "tau": tau, "rotation_deg": rot, "seed": seed,
           "steps": steps, "best_step": best_step, "best_mAP": round(base, 6),
           "best": {"Hit@1": round(base + 0.1, 6)}, "curve": []}
    return res, None


def write_sanity(folder, model, check, passed=True, prov=None):
    (folder / f"sanity_{model}_{check}.json").write_text(json.dumps(
        {"model": model, "check": check, "pass": passed, "provenance": prov or PROV}))


def with_fakes(fn):
    """Point the grid at a temporary results folder and fake training, then restore."""
    def wrapped():
        tmp = Path(tempfile.mkdtemp())
        saved = (T.RUNS, G.OUT, T.SANITY_DIR, T.run, T.load_fold, T.provenance)
        T.RUNS, G.OUT, T.SANITY_DIR = tmp / "runs", tmp, tmp
        T.run, T.load_fold, T.provenance = fake_run, (lambda fold: fold), (lambda: dict(PROV))
        for check in T.SANITY_CHECKS:
            write_sanity(tmp, "mlp", check)
        try:
            fn(tmp)
        finally:
            T.RUNS, G.OUT, T.SANITY_DIR, T.run, T.load_fold, T.provenance = saved
            shutil.rmtree(tmp)
    wrapped.__name__ = fn.__name__
    return wrapped


def quiet(fn, *args):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


@with_fakes
def test_selection_e1_and_reuse(tmp):
    CALLS.clear()
    sel = quiet(G.select, "mlp")
    assert len(CALLS) == 63 + 28 + 7                       # grid, confirmation, 8,000-step re-run
    assert sel["top2"] == ["lr=0.001,tau=0.1", "lr=0.003,tau=0.05"]
    assert sel["winner"] == {"lr": 3e-3, "tau": 0.05}      # wins on the 3-seed mean
    assert sel["budget_check"] == {"folds_in_last_10pct": 4, "extended_to_8000": True}
    assert sel["final_steps"] == 5600
    assert sel["winner_on_grid_edge"] == ["lr", "tau"]
    saved = json.loads(next((tmp / "runs" / "mlp").glob("*.json")).read_text())
    assert saved["provenance"] == PROV and "fold" in saved

    CALLS.clear()
    out = quiet(G.e1, "mlp")
    assert len(CALLS) == 14 and all(c[5] == 8000 for c in CALLS)   # 0° and 15°; 30° reused
    assert out["chosen_rotation_deg"] == 15.0

    CALLS.clear()
    quiet(G.select, "mlp")
    assert CALLS == []                                     # everything reused, nothing re-run


def expect_failure(text, exc=RuntimeError):
    try:
        quiet(G.select, "mlp")
    except exc as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f"expected a failure mentioning {text!r}")


@with_fakes
def test_mismatched_runs_stop_the_selection(tmp):
    quiet(G.select, "mlp")
    path = T.run_path("mlp", 2, 1e-3, 0.1, 30.0, 0, 4000)
    good = path.read_text()

    res = json.loads(good)
    res["tau"] = 0.2                                       # file describes another setting
    path.write_text(json.dumps(res))
    expect_failure("tau")

    res = json.loads(good)
    res["provenance"]["code_sha256"] = "b" * 64            # produced by other code
    path.write_text(json.dumps(res))
    expect_failure("code_sha256")

    res = json.loads(good)
    res["provenance"]["folds_sha256"] = "e" * 64           # produced with other folds
    path.write_text(json.dumps(res))
    expect_failure("folds_sha256")

    for key in ("qc_stage_b_sha256", "data_train_sha256", "data_val_sha256"):
        res = json.loads(good)
        res["provenance"][key] = "0" * 64                  # other QC settings or other features
        path.write_text(json.dumps(res))
        expect_failure(key)

    path.write_text(good[: len(good) // 2])                # half-written file
    expect_failure("unreadable")

    path.write_text(good)
    quiet(G.select, "mlp")                                 # restored: passes again

    T.provenance = lambda: {**PROV, "git_dirty": True}
    expect_failure("Uncommitted", SystemExit)


@with_fakes
def test_ranking_uses_full_precision(tmp):
    """0.600040 vs 0.600035: equal at 4 decimals, where the tie rule would pick the smaller
    learning rate. At full precision the higher mean wins."""
    global CLOSE
    CLOSE = True
    try:
        sel = quiet(G.select, "mlp")
    finally:
        CLOSE = False
    assert sel["top2"] == ["lr=0.003,tau=0.2", "lr=0.0003,tau=0.2"]
    assert sel["winner"] == {"lr": 3e-3, "tau": 0.2}
    assert sel["grid"]["lr=0.003,tau=0.2"]["mAP_mean"] == 0.600040


@with_fakes
def test_selection_needs_passed_and_current_sanity_checks(tmp):
    trial = tmp / "sanity_mlp_trial.json"
    trial.unlink()
    expect_failure("missing", SystemExit)
    write_sanity(tmp, "mlp", "trial", passed=False)
    expect_failure("did not pass", SystemExit)
    write_sanity(tmp, "mlp", "trial", prov={**PROV, "code_sha256": "b" * 64})
    expect_failure("code_sha256", SystemExit)
    write_sanity(tmp, "mlp", "trial", prov={**PROV, "data_val_sha256": "0" * 64})
    expect_failure("data_val_sha256", SystemExit)
    write_sanity(tmp, "cnn", "trial")
    trial.write_text((tmp / "sanity_cnn_trial.json").read_text())        # file of another model
    expect_failure("does not record model", SystemExit)
    write_sanity(tmp, "mlp", "trial")
    quiet(G.select, "mlp")                                                 # all good: runs


def test_a_failed_sanity_check_ends_with_an_error_and_is_saved():
    tmp = Path(tempfile.mkdtemp())
    saved = (T.SANITY_DIR, T.memorise, T.provenance)
    T.SANITY_DIR, T.provenance = tmp, (lambda: dict(PROV))
    T.memorise = lambda model: {"final_loss": 0.9, "final_batch_acc": 0.5, "pass": False}
    try:
        quiet(T.run_sanity, "cnn", "memorise")
        raise AssertionError("expected a non-zero exit")
    except SystemExit as e:
        assert e.code not in (0, None) and "FAILED" in str(e.code)
    finally:
        T.SANITY_DIR, T.memorise, T.provenance = saved
    res = json.loads((tmp / "sanity_cnn_memorise.json").read_text())
    assert res["pass"] is False and res["model"] == "cnn" and res["provenance"] == PROV
    shutil.rmtree(tmp)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
