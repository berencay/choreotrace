"""Test evaluation on synthetic data only (no real data, no test data).

Run: python -m tests.test_test_eval
"""
import contextlib
import io
import itertools
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import src.final as FN
import src.test_eval as TE
import src.train as T
from src.evaluate import evaluate
from src.train import FoldData


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def refused(fn, words):
    try:
        quiet(fn)
    except SystemExit as e:
        assert words in str(e), str(e)
        return
    raise AssertionError(f"expected a refusal mentioning {words!r}")


def random_meta(rng, n_genres=3, n_choreo=4, n_dancers=3, n_var=2):
    meta = []
    for g, c, d, v in itertools.product(range(n_genres), range(n_choreo), range(n_dancers), range(n_var)):
        meta.append((f"g{g}_c{c}_d{g}{d}_v{v}", f"g{g}", f"d{g}{d}", f"ch{c:02d}"))
    return meta


# ---------- the statistics against their definitions ----------

def test_top_five_follow_evaluate_order_and_tie_break():
    rng = np.random.default_rng(0)
    meta = random_meta(rng)
    for trial in range(5):
        scores = np.round(rng.normal(size=(len(meta), len(meta))), 1)    # many ties
        ev = evaluate(scores, meta, meta)
        top = TE.topk(scores, meta, meta)
        assert top.shape == (len(meta), 5) and np.array_equal(top[:, 0], TE.top1(scores, meta, meta))
        same = np.array([[TE.choreo(meta[q]) == TE.choreo(meta[j]) for j in row] for q, row in enumerate(top)])
        assert np.array_equal(same[:, 0].astype(float), ev["hit1"])     # rank 1 = Hit@1
        assert np.array_equal(same.any(axis=1).astype(float), ev["hit5"])  # ranks 1-5 = Hit@5
        for q, row in enumerate(top):
            assert all(meta[j][2] != meta[q][2] for j in row)          # never the own dancer
            assert len(set(row.tolist())) == 5
            s = scores[q, row]
            assert all(s[i] >= s[i + 1] for i in range(4))             # best first


def test_auc_equals_the_pairwise_definition_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = np.round(rng.normal(size=60), 1)
        y = rng.random(60) < 0.3
        pairs = [(1.0 if a > b else 0.5 if a == b else 0.0) for a in s[y] for b in s[~y]]
        assert abs(TE.auc(s, y) - np.mean(pairs)) < 1e-12
    assert TE.auc([3, 2, 1], [1, 0, 0]) == 1.0 and TE.auc([1, 1, 1], [1, 0, 0]) == 0.5


def test_holm_on_a_hand_computed_example():
    # sorted: 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> running max
    adj = TE.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(TE.holm([0.5, 0.9]), [1.0, 1.0])                 # capped at 1


def test_cluster_bootstrap_matches_a_direct_resample():
    rng = np.random.default_rng(2)
    clusters = rng.choice(list("abcdefgh"), size=40)
    values = rng.random(40)
    inv, counts = TE.bootstrap_counts(clusters, n_boot=50, seed=7)
    assert counts.shape == (50, 8) and (counts.sum(axis=1) == 8).all()  # K draws per resample
    labels = np.unique(clusters)
    draws = np.random.default_rng(7).integers(0, 8, size=(50, 8))      # the same draws
    star = TE.resampled_means(values, inv, counts)
    for b in range(50):
        rows = np.concatenate([np.flatnonzero(clusters == labels[k]) for k in draws[b]])
        assert abs(star[b] - values[rows].mean()) < 1e-12               # all queries of a draw, once per draw


def test_p_values_are_centred_and_never_zero():
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(30), 10)
    inv, counts = TE.bootstrap_counts(clusters, n_boot=2000, seed=2026)
    a = (rng.random(300) < 0.6).astype(float)
    assert TE.compare(a, a, inv, counts, with_p=True)["p"] == 1.0       # Δ̂ = 0
    strong = TE.compare(np.ones(300), np.zeros(300), inv, counts, with_p=True)
    assert strong["p"] == 1 / 2001 and strong["estimate"] == 1.0        # (0 + 1) / (B + 1)
    # p by the formula, recomputed directly
    b = (rng.random(300) < 0.5).astype(float)
    r = TE.compare(a, b, inv, counts, with_p=True)
    star = TE.resampled_means(a - b, inv, counts)
    est = (a - b).mean()
    assert r["p"] == (1 + np.sum(np.abs(star - est) >= abs(est) - TE.P_TOL)) / 2001
    assert r["ci95"][0] <= est <= r["ci95"][1]


def test_decision_rule():
    assert TE.decide(0.1, 0.01) == "A > B" and TE.decide(-0.1, 0.01) == "B > A"
    assert TE.decide(0.1, 0.05) == "no evidence of a difference"       # p must be < 0.05
    assert TE.decide(0.0, 0.0001) == "no evidence of a difference"


# ---------- the whole run on synthetic data ----------

GENRES = ("gBR", "gHO", "gJB", "gJS", "gKR", "gLH", "gLO", "gMH", "gPO", "gWA")
DEV_CH = ("ch01", "ch03", "ch04", "ch05", "ch07")
TEST_CH = {"gHO": ("ch02", "ch09"), "gJS": ("ch08", "ch09"), "gLH": ("ch10", "ch09"),
           "gMH": ("ch06", "ch09")}
SAME = {"gHO_ch02": "paddbre", "gJS_ch08": "paddbre", "gLH_ch03": "Paddbre ",   # dev, other case
        "gMH_ch06": "slide", "gLH_ch04": "slide", "gLH_ch10": "walk", "gPO_ch01": "walk"}


def synthetic():
    rng = np.random.default_rng(0)
    dev, test, fold = [], [], []
    for gi, g in enumerate(GENRES):
        for part, chs in (("dev", DEV_CH), ("test", TEST_CH.get(g, ("ch08", "ch09")))):
            for ci, c in enumerate(chs):
                base = rng.normal(size=(200, 54)).cumsum(axis=0) * 0.1
                for k in range(3):
                    d = f"d{gi * 3 + k:02d}"
                    n = int(rng.integers(380, 560))
                    t = np.linspace(0, 199, n)
                    x = np.stack([np.interp(t, np.arange(200), base[:, j]) for j in range(54)], axis=1)
                    x = (x + rng.normal(scale=0.05, size=x.shape)).astype(np.float32)
                    seq = (f"{g}_sBM_cAll_{d}_m{g[1:]}0_{c}", g, d, c, x)
                    (dev if part == "dev" else test).append(seq)
                    if part == "dev":
                        fold.append(ci)
    names = {f"{g}_{c}": SAME.get(f"{g}_{c}", f"{g}-{c}")
             for g in GENRES for c in DEV_CH + TEST_CH.get(g, ("ch08", "ch09"))}
    return dev, test, fold, names


DEV, TEST, FOLD, NAMES = synthetic()


def floors_of(dev, test):
    meta_d, meta_t = [o[:4] for o in dev], [o[:4] for o in test]
    keep = lambda ms: [m for m in ms if TE.choreo(m) not in TE.SHARED_TEST]
    out = {}
    for name, (q, g) in {"primary": (meta_t, meta_t + meta_d), "secondary": (meta_t, meta_t),
                         "sensitivity_primary": (keep(meta_t), meta_d + keep(meta_t)),
                         "sensitivity_secondary": (keep(meta_t), keep(meta_t))}.items():
        f = evaluate(np.zeros((len(q), len(g))), q, g)
        out[name] = (round(float(f["floor_random"].mean()), 4), round(float(f["floor_genre"].mean()), 4))
    return out


PROV = {"git_commit": "c" * 40, "git_dirty": False, "code_sha256": "a" * 64,
        "training_code_sha256": "r" * 64, "evaluation_code_sha256": "e" * 64,
        "folds_sha256": "f" * 64, "qc_stage_b_sha256": "q" * 64, "data_train_sha256": "t" * 64,
        "data_val_sha256": "v" * 64, "torch": "x", "python": "3", "numpy": "2", "machine": "test"}


def sandbox(fn):
    """Synthetic final models (trained by src.final) and a synthetic test set; every check
    that needs git or real data is replaced, the evaluation itself is the real code."""
    def wrapped():
        tmp = Path(tempfile.mkdtemp())
        for d in ("results", "splits", "config"):
            (tmp / d).mkdir()
        for model, rot in (("mlp", 0.0), ("cnn", 30.0)):
            (tmp / "results" / f"selection_{model}.json").write_text(json.dumps(
                {"winner": {"lr": 3e-4, "tau": 0.05}, "steps": 40, "final_steps": 20,
                 "budget_check": {"extended_to_8000": False}, "provenance": PROV}))
            (tmp / "results" / f"e1_{model}.json").write_text(json.dumps(
                {"lr": 3e-4, "tau": 0.05, "chosen_rotation_deg": rot, "provenance": PROV}))
        (tmp / "splits" / "choreo_names.json").write_text(json.dumps({"names": NAMES}))
        (tmp / "config" / "final_config.json").write_text("{}")
        saved = [(mod, k, getattr(mod, k)) for mod, k in (
            (T, "ROOT"), (T, "load_fold"), (T, "provenance"), (T, "cache_sha256"),
            (FN, "RESULTS"), (FN, "MODELS_DIR"), (FN, "MANIFEST"), (FN, "FINAL_CONFIG"),
            (FN, "check_frozen"), (TE, "OUT"), (TE, "NAMES"), (TE, "load_split"),
            (TE, "qc_settings"), (TE, "is_committed"), (TE, "EXPECTED_FLOORS"))]
        T.ROOT, T.provenance, T.cache_sha256 = tmp, (lambda: dict(PROV)), (lambda part: "h" * 64)
        T.load_fold = lambda fold: FoldData(DEV, FOLD, fold, 96, 1)
        FN.RESULTS, FN.MODELS_DIR = tmp / "results", tmp / "models"
        FN.MANIFEST, FN.FINAL_CONFIG = tmp / "results" / "final_models.json", tmp / "config" / "final_config.json"
        FN.check_frozen = lambda: {"B1_dtw": {"window": "5%"}, "final_training_commit": "c" * 40}
        TE.OUT, TE.NAMES = tmp / "results" / "test_results.json", tmp / "splits" / "choreo_names.json"
        TE.load_split = lambda part: {"val": [], "train": DEV, "test": TEST}[part]
        TE.qc_settings = lambda: (1, 96, 30.0)
        TE.is_committed = lambda path: True
        TE.EXPECTED_FLOORS = floors_of(DEV, TEST)
        try:
            quiet(FN.train_all)
            fn(tmp)
        finally:
            for mod, k, v in saved:
                setattr(mod, k, v)
            shutil.rmtree(tmp)
    wrapped.__name__ = fn.__name__
    return wrapped


@sandbox
def test_the_single_run_end_to_end(tmp):
    r = quiet(TE.main)
    n_test, n_shared = len(TEST), sum(TE.choreo(o) in TE.SHARED_TEST for o in TEST)
    p = r["primary"]
    assert p["queries"] == n_test and p["clusters"] == 20 and p["dropped_queries"] == 0
    assert r["sensitivity_primary"]["queries"] == n_test - n_shared == 48
    assert r["sensitivity_primary"]["clusters"] == 16 and r["secondary"]["clusters"] == 20
    assert [h["test"] for h in p["holm"]] == ["M1 - B1", "M2 - B1", "M2 - M1",
                                               "M1 - floor", "M2 - floor", "B1 - floor"]
    assert all(h["p_holm"] >= h["p"] and 0 < h["p"] <= 1 for h in p["holm"])
    assert "p" not in r["secondary"]["comparisons"]["M2 - M1"]["Hit@1"]     # tests: primary only
    assert "p" not in p["comparisons"]["M2 - M1"]["mAP"]                    # secondary metric: CI only
    pq = r["per_query_primary"]
    for m in TE.METHODS:                                   # summary = mean of the per-query scores
        assert abs(p["metrics"][m]["Hit@1"]["estimate"] - np.mean(pq[f"{m}_hit1"])) < 1e-12
        diff = p["comparisons"][f"{m} - floor"]["Hit@1"]["estimate"]
        assert abs(diff - (np.mean(pq[f"{m}_hit1"]) - np.mean(pq["floor_genre"]))) < 1e-12
    assert len(p["seed_level"]["M1"]["Hit@1"]["values"]) == 5 and p["seed_level"]["B1"]["Hit@1"]["sd"] is None
    assert len(p["auc"]["M2"]["within_genre"]["values"]) == 5 and "B1_unconstrained" in p["auc"]
    assert p["same_name_confusion"]["queries"] == n_shared
    assert np.array(pq["M1_top5"]).shape == (5, n_test, 5) and np.array(pq["B1_top5"]).shape == (1, n_test, 5)
    for m in TE.METHODS:                                   # saved lists agree with the saved scores
        top = np.array(pq[f"{m}_top5"])
        same = np.array([[[name[:3] + name[-5:] == q[:3] + q[-5:] for name in row]
                          for row, q in zip(seed, pq["query"])] for seed in top])
        assert np.allclose(same[:, :, 0].mean(axis=0), pq[f"{m}_hit1"])
        assert np.allclose(same.any(axis=2).mean(axis=0), pq[f"{m}_hit5"])
    assert set(p["unconstrained_dtw_descriptive"]) == {"metrics", "B1 - unconstrained", "per_genre_Hit@1"}
    assert len(p["per_genre_Hit@1"]) == 10
    json.loads(TE.OUT.read_text())                         # saved and readable
    refused(TE.main, "evaluated")                          # the test is run once


@sandbox
def test_wrong_floors_stop_before_any_score(tmp):
    TE.EXPECTED_FLOORS = {**TE.EXPECTED_FLOORS, "primary": (0.0068, 0.0982)}
    called = []
    saved = TE.learned_scores
    TE.learned_scores = lambda *a: called.append(1)
    try:
        refused(TE.main, "Stopped before any score")
    finally:
        TE.learned_scores = saved
    assert not called and not TE.OUT.exists()


@sandbox
def test_refuses_without_committed_name_table_or_with_another_split(tmp):
    TE.is_committed = lambda path: False
    refused(TE.main, "not committed")
    TE.is_committed = lambda path: True
    names = dict(NAMES, **{"gBR_ch09": "walk"})            # one more shared-name test choreography
    TE.NAMES.write_text(json.dumps({"names": names}))
    refused(TE.main, "shared-name")
    assert not TE.OUT.exists()


@sandbox
def test_same_name_confusion_counts_only_other_genres(tmp):
    meta = [o[:4] for o in DEV + TEST]
    q = [i for i, m in enumerate(meta) if TE.choreo(m) in TE.SHARED_TEST]
    target = {"gHO_ch02": "gLH_ch03", "gJS_ch08": "gHO_ch02", "gMH_ch06": "gMH_ch09",  # last: same genre
              "gLH_ch10": "gPO_ch01"}
    S = np.zeros((len(q), len(meta)))
    for r, i in enumerate(q):
        for j, m in enumerate(meta):
            if TE.choreo(m) == target[TE.choreo(meta[i])] and m[2] != meta[i][2]:
                S[r, j] = 1.0                                 # force this top-1 choreography
    res = TE.same_name_confusion({"X": [S]}, list(range(len(q))), [meta[i] for i in q], meta, NAMES, ("X",))
    per = {c: 3 for c in TE.SHARED_TEST}                       # 3 queries per choreography
    assert res["X"]["count_per_seed"] == [per["gHO_ch02"] + per["gJS_ch08"] + per["gLH_ch10"]]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
