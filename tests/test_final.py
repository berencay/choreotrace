"""Final training and freeze on synthetic data (no real data, no test data).

Run: python -m tests.test_final
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import src.final as FN
import src.train as T
from src.train import FoldData

PROV = {"git_commit": "c" * 40, "git_dirty": False, "code_sha256": "a" * 64,
        "folds_sha256": "f" * 64, "qc_stage_b_sha256": "q" * 64, "data_train_sha256": "t" * 64,
        "data_val_sha256": "v" * 64, "torch": "x", "python": "3", "numpy": "2", "machine": "test",
        "training_code_sha256": "r" * 64, "evaluation_code_sha256": "e" * 64}
HAVE_GIT = shutil.which("git") is not None


def structured_dev(n_genres=10, n_choreo=7, dancers=("d01", "d02", "d03"), seed=0):
    """Same choreography = same base movement plus dancer noise, so retrieval is learnable."""
    rng = np.random.default_rng(seed)
    dev, fold = [], []
    for g in range(n_genres):
        for c in range(n_choreo):
            base = rng.normal(size=(200, 54)).cumsum(axis=0) * 0.1
            for d in dancers:
                n = int(rng.integers(380, 560))
                t = np.linspace(0, 199, n)
                x = np.stack([np.interp(t, np.arange(200), base[:, k]) for k in range(54)], axis=1)
                x = x + rng.normal(scale=0.05, size=x.shape)
                dev.append((f"g{g:02d}_sBM_cAll_{d}_m0_ch{c:02d}", f"g{g:02d}", d, f"ch{c:02d}",
                            x.astype(np.float32)))
                fold.append(c)
    return dev, fold


DEV, FOLD = structured_dev()


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def git(tmp, *args):
    subprocess.run(["git", *args], cwd=tmp, check=True, capture_output=True)


def commit(tmp, *paths):
    git(tmp, "add", *[str(Path(p).relative_to(tmp)) for p in paths])
    git(tmp, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")


def refused(fn, words):
    try:
        quiet(fn)
    except SystemExit as e:
        assert words in str(e), str(e)
        return
    raise AssertionError(f"expected a refusal mentioning {words!r}")


def sandbox(fn):
    """Temporary git repository with selection, E1 and DTW results; fake provenance."""
    def wrapped():
        if not HAVE_GIT:
            print(f"  (git not found: {fn.__name__} skipped)")
            return
        tmp = Path(tempfile.mkdtemp())
        git(tmp, "init", "-q")
        (tmp / "results").mkdir()
        for model, rot in (("mlp", 0.0), ("cnn", 30.0)):
            (tmp / "results" / f"selection_{model}.json").write_text(json.dumps(
                {"winner": {"lr": 3e-4, "tau": 0.05}, "steps": 40, "final_steps": 20,
                 "budget_check": {"extended_to_8000": False}, "provenance": PROV}))
            (tmp / "results" / f"e1_{model}.json").write_text(json.dumps(
                {"lr": 3e-4, "tau": 0.05, "chosen_rotation_deg": rot, "provenance": PROV}))
        (tmp / "results" / "dtw_cv.json").write_text(json.dumps({"chosen_window": "5%"}))
        saved = (T.ROOT, T.load_fold, T.provenance, FN.RESULTS, FN.MODELS_DIR, FN.MANIFEST,
                 FN.FINAL_CONFIG)
        T.ROOT, T.provenance = tmp, (lambda: dict(PROV))
        T.load_fold = lambda fold: FoldData(DEV, FOLD, fold, 96, 1)
        FN.RESULTS, FN.MODELS_DIR = tmp / "results", tmp / "models"
        FN.MANIFEST, FN.FINAL_CONFIG = tmp / "results" / "final_models.json", tmp / "config" / "final_config.json"
        try:
            fn(tmp)
        finally:
            (T.ROOT, T.load_fold, T.provenance, FN.RESULTS, FN.MODELS_DIR, FN.MANIFEST,
             FN.FINAL_CONFIG) = saved
            shutil.rmtree(tmp)
    wrapped.__name__ = fn.__name__
    return wrapped


@sandbox
def test_final_training_follows_the_selected_settings(tmp):
    m = quiet(FN.train_all)
    assert m["n_training_sequences"] == len(DEV)                  # all 70 choreographies train
    assert len(m["models"]) == 10
    for e in m["models"]:
        assert e["steps"] == 20 and e["schedule_steps"] == 40          # D16
        assert e["rotation_deg"] == (30.0 if e["model"] == "cnn" else 0.0)  # E1 choice per model
        assert e["final_lr"] == T.cosine_lr(3e-4, 19, 40)
        assert T.sha256_file(tmp / e["path"]) == e["file_sha256"]
    again = quiet(FN.train_all)                                    # same seeds, same weights
    assert [e["weights_sha256"] for e in again["models"]] == [e["weights_sha256"] for e in m["models"]]


@sandbox
def test_saved_models_give_the_trained_embeddings(tmp):
    m = quiet(FN.train_all)
    data = T.load_fold(-1)
    X = data.clean_inputs()[:16]
    for model in ("mlp", "cnn"):
        _, net = T.run(data, model, 3e-4, 0.05, 30.0 if model == "cnn" else 0.0, 0, 20,
                       schedule_steps=40, final=True, log=lambda *_: None)
        loaded = FN.load_final(model, 0, X.shape[1], m)
        assert np.abs(loaded.embed(X)[0] - net.embed(X)[0]).max() < 1e-6


@sandbox
def test_freeze_once_and_only_with_matching_files(tmp):
    quiet(FN.train_all)
    commit(tmp, FN.MANIFEST)
    cfg = quiet(FN.freeze)
    assert cfg["B1_dtw"]["window"] == "5%" and cfg["M1_mlp"]["seeds"] == [0, 1, 2, 3, 4]
    assert cfg["M2_cnn"]["rotation_deg"] == 30.0 and cfg["M1_mlp"]["steps"] == 20
    assert cfg["training_code_sha256"] == "r" * 64 and cfg["evaluation_code_sha256"] == "e" * 64
    refused(FN.freeze, "already exists")
    FN.FINAL_CONFIG.unlink()
    path = tmp / "models" / "cnn" / "seed3.pt"
    path.write_bytes(path.read_bytes() + b"x")                     # altered model file
    refused(FN.freeze, "does not match")
    assert not FN.FINAL_CONFIG.exists()


@sandbox
def test_freeze_needs_committed_manifest_and_unchanged_training_code(tmp):
    quiet(FN.train_all)
    refused(FN.freeze, "Commit results/final_models.json")         # manifest not in git
    commit(tmp, FN.MANIFEST)
    FN.MANIFEST.write_text(FN.MANIFEST.read_text() + " ")           # changed after the commit
    refused(FN.freeze, "Commit results/final_models.json")
    git(tmp, "checkout", "--", "results/final_models.json")
    T.provenance = lambda: {**PROV, "training_code_sha256": "0" * 64}  # training code edited after F1
    refused(FN.freeze, "training code has changed")
    T.provenance = lambda: {**PROV, "evaluation_code_sha256": "0" * 64}  # evaluation code added: fine
    assert quiet(FN.freeze)["evaluation_code_sha256"] == "0" * 64
    FN.FINAL_CONFIG.unlink()
    m = json.loads(FN.MANIFEST.read_text())                           # manifest made before D20
    del m["provenance"]["training_code_sha256"]
    FN.MANIFEST.write_text(json.dumps(m))
    commit(tmp, FN.MANIFEST)
    refused(FN.freeze, "made before D20")
    assert not FN.FINAL_CONFIG.exists()


@sandbox
def test_check_frozen_before_the_test_run(tmp):
    quiet(FN.train_all)
    commit(tmp, FN.MANIFEST)
    refused(FN.check_frozen, "not committed")                       # no frozen file yet
    quiet(FN.freeze)
    refused(FN.check_frozen, "not committed")                       # frozen but not committed
    commit(tmp, FN.FINAL_CONFIG)
    assert FN.check_frozen()["M2_cnn"]["steps"] == 20
    for key in ("training_code_sha256", "evaluation_code_sha256", "data_val_sha256"):
        T.provenance = lambda: {**PROV, key: "0" * 64}
        refused(FN.check_frozen, key)
    T.provenance = lambda: dict(PROV)
    FN.MANIFEST.write_text(FN.MANIFEST.read_text() + " ")
    refused(FN.check_frozen, "final_models.json")


def test_training_code_list_matches_the_real_imports():
    """TRAINING_CODE must hold every src module that final training and the CNN import."""
    out = subprocess.run([sys.executable, "-c",
                          "import sys, src.final, src.cnn; print(' '.join(sorted(m for m in sys.modules "
                          "if m == 'src' or m.startswith('src.'))))"],
                         cwd=T.ROOT, capture_output=True, text=True, check=True).stdout.split()
    files = {"__init__.py" if m == "src" else m.split(".", 1)[1] + ".py" for m in out}
    assert files == set(T.TRAINING_CODE), files ^ set(T.TRAINING_CODE)


@sandbox
def test_selection_on_other_data_is_refused(tmp):
    sel = json.loads((tmp / "results" / "selection_mlp.json").read_text())
    sel["provenance"] = {**PROV, "data_train_sha256": "0" * 64}
    (tmp / "results" / "selection_mlp.json").write_text(json.dumps(sel))
    try:
        quiet(FN.train_all)
        raise AssertionError("expected a refusal")
    except SystemExit as e:
        assert "data_train_sha256" in str(e)


def test_final_mode_returns_the_trained_model_without_evaluation():
    data = FoldData(DEV, FOLD, -1, 96, 1)
    res, net = T.run(data, "mlp", 3e-4, 0.05, 0.0, 0, 10, final=True, log=lambda *_: None)
    assert res["curve"] == [] and res["best_step"] is None
    assert hasattr(net, "embed")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
