"""Test evaluation, run ONCE (PROTOCOL.md §6 with Amendment A1, §7; registered as T1).

  python -m src.test_eval

Before any test data is read:
  1. check_frozen(): config/final_config.json is committed, and the training code,
     evaluation code, data hashes and model manifest are exactly what it records (D20).
  2. results/test_results.json must not exist: the test is evaluated once.
  3. splits/choreo_names.json (same-name analysis) must be committed unchanged.
Then:
  4. The test data are loaded (the loader opens them only after the committed freeze).
     Gallery check from names only, before any score: the floors of the four galleries
     must equal the registered values, otherwise the run stops.
  5. Scores: M1 and M2 (final models, seeds 0-4; cosine of the embeddings), B1 (DTW with
     the frozen window; score = -distance) and unconstrained DTW (descriptive row, A1).
     Model inputs and DTW frames use the standardisation of all 70 development
     choreographies, checked against the manifest.
  6. Statistics (§6): per-query scores (learned models: mean over seeds), choreography-
     cluster bootstrap (B = 10,000, numpy.random.default_rng(2026), unstratified, gallery
     fixed), 95% percentile intervals, centred two-sided p-values, Holm over the 6
     registered tests, decision rule of §1. Other galleries and secondary metrics: CIs only.
  7. Nothing about the results is printed until everything is computed and saved. The
     per-query scores and the first five items of every ranking (D22) are saved too, so
     error analysis and the demo never need a second pass over the test data.
"""
import hashlib
import json
import time

import numpy as np

import src.final as FN
import src.train as T
from src.choreo_names import same_name_other_genre, shared_names
from src.evaluate import evaluate
from src.pipeline import block_average, is_committed, load_split, qc_settings, standardise
from src.run_dtw_cv import BLOCK, WINDOWS, checked_radius
from src.dtw import dtw
from src.train import FoldData

OUT = T.ROOT / "results" / "test_results.json"
NAMES = T.ROOT / "splits" / "choreo_names.json"
B = 10_000
BOOT_SEED = 2026
ALPHA = 0.05
P_TOL = 1e-12          # |Δ* − Δ̂| ≥ |Δ̂| is counted with this float tolerance (ties count as extreme)
METRICS = {"hit1": "Hit@1", "hit5": "Hit@5", "ap": "mAP"}
METHODS = ("M1", "M2", "B1")
PAIRS = (("M1", "B1"), ("M2", "B1"), ("M2", "M1"))
HOLM_FAMILY = PAIRS + (("M1", "floor"), ("M2", "floor"), ("B1", "floor"))
SHARED_TEST = ("gHO_ch02", "gJS_ch08", "gLH_ch10", "gMH_ch06")   # PROTOCOL.md §2
# (random, genre-only) Hit@1 floors, recomputed from sequence names before the test run:
# primary and secondary are the protocol values (A1, §6); sensitivity values registered in T1.
EXPECTED_FLOORS = {"primary": (0.0068, 0.0982), "secondary": (0.0231, 0.3332),
                   "sensitivity_primary": (0.0070, 0.1015),
                   "sensitivity_secondary": (0.0267, 0.3875)}


# ---------- gallery rule (same rule as src/evaluate.py) ----------

def choreo(m):
    return f"{m[1]}_{m[3]}"


def answerable(q_meta, g_meta):
    """Queries with at least one positive once their own dancer is removed (evaluate() drops
    the others; none are expected on test)."""
    g_dancer = np.array([m[2] for m in g_meta])
    g_key = np.array([choreo(m) for m in g_meta])
    return np.array([((g_key == choreo(q)) & (g_dancer != q[2])).any() for q in q_meta])


def pair_masks(q_meta, g_meta):
    """(kept, positive, same_genre) masks of shape (queries, gallery)."""
    q_dancer, g_dancer = np.array([m[2] for m in q_meta]), np.array([m[2] for m in g_meta])
    q_genre, g_genre = np.array([m[1] for m in q_meta]), np.array([m[1] for m in g_meta])
    q_key = np.array([choreo(m) for m in q_meta])
    g_key = np.array([choreo(m) for m in g_meta])
    kept = q_dancer[:, None] != g_dancer[None, :]
    return kept, kept & (q_key[:, None] == g_key[None, :]), q_genre[:, None] == g_genre[None, :]


def topk(scores, q_meta, g_meta, k=5):
    """Indices of each query's k top-ranked gallery items (queries, k), with evaluate()'s
    gallery rule, order and tie-break. Only reads the ranking; changes nothing (D22)."""
    g_name = np.array([m[0] for m in g_meta])
    g_dancer = np.array([m[2] for m in g_meta])
    name_rank = np.argsort(np.argsort(g_name))
    out = []
    for qi, q in enumerate(q_meta):
        idx = np.flatnonzero(g_dancer != q[2])
        out.append(idx[np.lexsort((name_rank[idx], -scores[qi, idx]))][:k])
    return np.array(out, dtype=np.int64)


def top1(scores, q_meta, g_meta):
    """Index of each query's top-ranked gallery item."""
    return topk(scores, q_meta, g_meta, k=1)[:, 0]


# ---------- statistics ----------

def auc(scores, labels):
    """ROC-AUC = Mann-Whitney U / (n_pos * n_neg), with average ranks: a tie counts 1/2."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    order = np.argsort(s, kind="mergesort")
    _, first, counts = np.unique(s[order], return_index=True, return_counts=True)
    ranks = np.empty(len(s))
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)      # 1-based average ranks
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_counts(clusters, n_boot=B, seed=BOOT_SEED):
    """Each resample draws all K clusters with replacement (unstratified). Returns the cluster
    index of every query and a (n_boot, K) matrix: how often each cluster was drawn."""
    labels, inv = np.unique(np.asarray(clusters), return_inverse=True)
    K = len(labels)
    draws = np.random.default_rng(seed).integers(0, K, size=(n_boot, K))
    counts = np.zeros((n_boot, K), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(n_boot), K), draws.ravel()), 1)
    return inv, counts


def resampled_means(values, inv, counts):
    """Mean per-query score over the resampled queries (a drawn cluster brings all its
    queries, once per draw), for every resample."""
    K = counts.shape[1]
    sums = np.bincount(inv, weights=values, minlength=K)
    n = np.bincount(inv, minlength=K)
    return (counts @ sums) / (counts @ n)


def interval(values, inv, counts):
    star = resampled_means(values, inv, counts)
    return {"estimate": float(np.mean(values)),
            "ci95": [float(x) for x in np.percentile(star, [2.5, 97.5])]}


def compare(a, b, inv, counts, with_p=False):
    """Paired difference A − B on the same resampled clusters. Two-sided p-value centred on
    the null (Hall & Wilson 1991): p = (1 + #{|Δ* − Δ̂| ≥ |Δ̂|}) / (B + 1)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    est = float(d.mean())
    star = resampled_means(d, inv, counts)
    out = {"estimate": est, "ci95": [float(x) for x in np.percentile(star, [2.5, 97.5])]}
    if with_p:
        extreme = int(np.sum(np.abs(star - est) >= abs(est) - P_TOL))
        out["p"] = (1 + extreme) / (len(star) + 1)
    return out


def holm(p):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj
    return out


def decide(estimate, p_adjusted):
    """§1: 'A beats B' needs a Holm-adjusted p < 0.05 and Δ̂ > 0."""
    if p_adjusted < ALPHA and estimate > 0:
        return "A > B"
    if p_adjusted < ALPHA and estimate < 0:
        return "B > A"
    return "no evidence of a difference"


# ---------- one gallery ----------

def analyse(S, q_sel, g_sel, meta_q, meta_g, methods=METHODS, holm_family=False):
    """S: {method: [score matrix (all test queries x whole gallery)], one per seed}.
    q_sel, g_sel: rows and columns of this analysis."""
    qm, gm = [meta_q[i] for i in q_sel], [meta_g[j] for j in g_sel]
    ok = answerable(qm, gm)
    qm = [m for m, k in zip(qm, ok) if k]
    rows = np.asarray(q_sel)[ok]
    per, seeds, floor = {}, {}, None
    for m in methods:
        runs = [evaluate(M[np.ix_(rows, g_sel)], qm, gm) for M in S[m]]
        per[m] = {k: np.mean([r[k] for r in runs], axis=0) for k in METRICS}
        seeds[m] = {METRICS[k]: [float(r[k].mean()) for r in runs] for k in METRICS}
        if floor is None:
            floor = {"genre": runs[0]["floor_genre"], "random": runs[0]["floor_random"]}
    inv, counts = bootstrap_counts([choreo(q) for q in qm])
    res = {"queries": len(qm), "dropped_queries": int((~ok).sum()), "clusters": int(counts.shape[1]),
           "floors": {"random_Hit@1": float(floor["random"].mean()),
                      "genre_Hit@1": float(floor["genre"].mean())},
           "metrics": {m: {METRICS[k]: interval(per[m][k], inv, counts) for k in METRICS}
                       for m in methods},
           "seed_level": {m: {name: {"values": v, "mean": float(np.mean(v)),
                                     "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
                              for name, v in seeds[m].items()} for m in methods},
           "comparisons": {}}
    for a, b in PAIRS:
        res["comparisons"][f"{a} - {b}"] = {
            METRICS[k]: compare(per[a][k], per[b][k], inv, counts, with_p=holm_family and k == "hit1")
            for k in METRICS}
    for a in METHODS:
        res["comparisons"][f"{a} - floor"] = {
            "Hit@1": compare(per[a]["hit1"], floor["genre"], inv, counts, with_p=holm_family)}
    if holm_family:
        tests = [f"{a} - {b}" for a, b in HOLM_FAMILY]
        raw = [res["comparisons"][t]["Hit@1"]["p"] for t in tests]
        res["holm"] = [{"test": t, "estimate": res["comparisons"][t]["Hit@1"]["estimate"],
                        "ci95": res["comparisons"][t]["Hit@1"]["ci95"], "p": p, "p_holm": float(ph),
                        "decision": decide(res["comparisons"][t]["Hit@1"]["estimate"], ph)}
                       for t, p, ph in zip(tests, raw, holm(raw))]
    genres = sorted({q[1] for q in qm})
    g_of = np.array([q[1] for q in qm])
    res["per_genre_Hit@1"] = {g: {**{m: float(per[m]["hit1"][g_of == g].mean()) for m in methods},
                                  "floor_genre": float(floor["genre"][g_of == g].mean()),
                                  "queries": int((g_of == g).sum())} for g in genres}
    res["_per_query"] = {"rows": rows, "meta": qm, "scores": per, "floor": floor}
    return res


def auc_table(S, q_sel, meta_q, meta_g, methods):
    """AUC over all kept (query, gallery item) pairs, and within genre; per seed."""
    kept, pos, same_genre = pair_masks([meta_q[i] for i in q_sel], meta_g)
    out = {}
    for m in methods:
        vals = {"all": [], "within_genre": []}
        for M in S[m]:
            X = M[q_sel]
            vals["all"].append(auc(X[kept], pos[kept]))
            vals["within_genre"].append(auc(X[kept & same_genre], pos[kept & same_genre]))
        out[m] = {k: {"values": v, "mean": float(np.mean(v)),
                      "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None} for k, v in vals.items()}
    return out


def same_name_confusion(S, q_sel, meta_q, meta_g, names, methods):
    """For the queries of the 4 shared-name test choreographies: how often the top-1 item is
    a choreography of another genre with the same name (in test or development)."""
    qs = [i for i in q_sel if choreo(meta_q[i]) in SHARED_TEST]
    qm = [meta_q[i] for i in qs]
    out = {"queries": len(qs)}
    for m in methods:
        counts, hits = [], {}
        for M in S[m]:
            best = top1(M[qs], qm, meta_g)
            same = [same_name_other_genre(choreo(q), choreo(meta_g[j]), names) for q, j in zip(qm, best)]
            counts.append(int(sum(same)))
            for q, j, s in zip(qm, best, same):
                if s:
                    key = f"{choreo(q)} -> {choreo(meta_g[j])}"
                    hits[key] = hits.get(key, 0) + 1
        out[m] = {"count_per_seed": counts, "mean_count": float(np.mean(counts)),
                  "share": float(np.mean(counts)) / len(qs), "matches_over_seeds": hits}
    return out


# ---------- scores ----------

def stats_sha256(mean, std):
    """Same hash as results/final_models.json (src/final.py)."""
    return hashlib.sha256(json.dumps([mean.tolist(), std.tolist()]).encode()).hexdigest()


def learned_scores(data, q_idx, manifest):
    X = data.clean_inputs()
    S = {}
    for model, key in (("mlp", "M1"), ("cnn", "M2")):
        S[key] = []
        for seed in FN.SEEDS:
            net = FN.load_final(model, seed, X.shape[1], manifest)
            E, _ = net.embed(X)
            S[key].append(E[q_idx] @ E.T)
    return S


def dtw_scores(seqs, meta, q_idx, share):
    """-distance for every (test query, gallery item) pair of different dancers; NaN for
    the query's own dancer (never used: the gallery rule removes them)."""
    out = np.full((len(q_idx), len(seqs)), np.nan)
    for r, i in enumerate(q_idx):
        for j, b in enumerate(seqs):
            if meta[j][2] != meta[i][2]:
                out[r, j] = -dtw(seqs[i], b, checked_radius(len(seqs[i]), len(b), share))
    kept, _, _ = pair_masks([meta[i] for i in q_idx], meta)
    if not np.isfinite(out[kept]).all():
        raise RuntimeError("non-finite DTW distance")
    return out


def clean(obj):
    """Drop the internal per-query arrays before saving the summary part."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items() if not k.startswith("_")}
    return obj


# ---------- the single run ----------

def main(log=print):
    t0 = time.perf_counter()
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(T.ROOT)} exists: the test has been evaluated. It is run once.")
    config = FN.check_frozen()
    if not is_committed(NAMES):
        raise SystemExit(f"{NAMES.relative_to(T.ROOT)} is missing or not committed unchanged.")
    names = json.loads(NAMES.read_text())["names"]
    manifest = json.loads(FN.MANIFEST.read_text())
    prov = T.provenance()

    up_axis, T_len, _ = qc_settings()
    dev = load_split("val") + load_split("train")
    test = load_split("test")
    meta = [tuple(o[:4]) for o in dev + test]
    q_idx = np.arange(len(dev), len(dev) + len(test))           # test queries
    meta_q = [meta[i] for i in q_idx]
    if {choreo(m) for m in meta_q} & shared_names(names) != set(SHARED_TEST):
        raise SystemExit("splits/choreo_names.json does not give exactly the 4 shared-name test "
                         f"choreographies of PROTOCOL.md §2 {SHARED_TEST}.")
    all_g = np.arange(len(meta))
    test_g = q_idx
    keep4 = np.array([choreo(m) not in SHARED_TEST for m in meta])
    galleries = {"primary": (np.arange(len(test)), all_g),
                 "secondary": (np.arange(len(test)), test_g),
                 "sensitivity_primary": (np.flatnonzero(keep4[q_idx]), all_g[keep4]),
                 "sensitivity_secondary": (np.flatnonzero(keep4[q_idx]), test_g[keep4[test_g]])}

    # Gallery check from names only, before any score is computed.
    for name, (qs, gs) in galleries.items():
        qm, gm = [meta_q[i] for i in qs], [meta[j] for j in gs]
        f = evaluate(np.zeros((len(qm), len(gm))), qm, gm)
        got = (round(float(f["floor_random"].mean()), 4), round(float(f["floor_genre"].mean()), 4))
        if got != EXPECTED_FLOORS[name]:
            raise SystemExit(f"{name} gallery: floors {got}, registered {EXPECTED_FLOORS[name]}. "
                             "Stopped before any score was computed.")
    log("Gallery check passed (floors equal the registered values). Computing scores ...")

    data = FoldData(dev + test, [0] * len(dev) + [1] * len(test), 1, T_len, up_axis)  # fit on dev only
    if stats_sha256(data.mean, data.std) != manifest["standardisation"]["sha256"]:
        raise SystemExit("Standardisation differs from the one of the final models.")
    t1 = time.perf_counter()
    S = learned_scores(data, q_idx, manifest)
    t2 = time.perf_counter()
    window = config["B1_dtw"]["window"]
    seqs = [block_average(standardise(o[4], data.mean, data.std), BLOCK) for o in dev + test]
    S["B1"] = [dtw_scores(seqs, meta, q_idx, WINDOWS[window])]
    t3 = time.perf_counter()
    descriptive = window != "unconstrained"
    if descriptive:
        S["B1_unconstrained"] = [dtw_scores(seqs, meta, q_idx, None)]
    t4 = time.perf_counter()
    log("Scores computed. Statistics ...")

    results = {"label": "test, single run (PROTOCOL.md §6 + A1, EXPERIMENTS T1)",
               "provenance": prov, "final_config_sha256": T.sha256_file(FN.FINAL_CONFIG),
               "final_training_commit": config["final_training_commit"],
               "choreo_names_sha256": T.sha256_file(NAMES),
               "test_data_sha256": T.cache_sha256("test"),
               "n_test_sequences": len(test), "n_development_sequences": len(dev),
               "settings": {"bootstrap": B, "bootstrap_seed": BOOT_SEED, "alpha": ALPHA,
                            "p_tolerance": P_TOL, "ci": "2.5 and 97.5 percentiles (numpy, linear)",
                            "dtw_window": window, "seeds": list(FN.SEEDS)}}
    for name, (qs, gs) in galleries.items():
        results[name] = analyse(S, qs, gs, meta_q, meta, holm_family=(name == "primary"))
    prim = results["primary"]
    qs, gs = galleries["primary"]
    prim["auc"] = auc_table({k: [M[:, gs] for M in v] for k, v in S.items()}, qs, meta_q,
                            [meta[j] for j in gs], list(S))
    prim["same_name_confusion"] = same_name_confusion({k: [M[:, gs] for M in v] for k, v in S.items()},
                                                      list(qs), meta_q, [meta[j] for j in gs], names,
                                                      METHODS + (("B1_unconstrained",) if descriptive else ()))
    if descriptive:
        u = analyse(S, qs, gs, meta_q, meta, methods=("B1_unconstrained", "B1") + METHODS[:2])
        inv, counts = bootstrap_counts([choreo(q) for q in u["_per_query"]["meta"]])
        prim["unconstrained_dtw_descriptive"] = {
            "metrics": u["metrics"]["B1_unconstrained"],
            "B1 - unconstrained": {METRICS[k]: compare(u["_per_query"]["scores"]["B1"][k],
                                                       u["_per_query"]["scores"]["B1_unconstrained"][k],
                                                       inv, counts) for k in METRICS},
            "per_genre_Hit@1": {g: v["B1_unconstrained"] for g, v in u["per_genre_Hit@1"].items()}}
    pq = prim["_per_query"]
    gm = [meta[j] for j in gs]
    results["per_query_primary"] = {
        "query": [q[0] for q in pq["meta"]],
        "floor_genre": pq["floor"]["genre"].tolist(),
        **{f"{m}_{k}": pq["scores"][m][k].tolist() for m in METHODS for k in METRICS},
        **{f"{m}_top5": [[[gm[j][0] for j in row] for row in topk(M[np.ix_(pq["rows"], gs)], pq["meta"], gm)]
                         for M in S[m]] for m in S}}       # [seed][query][rank 1-5]; rank 1 = top-1
    results["minutes"] = {"embeddings": round((t2 - t1) / 60, 2), "dtw": round((t3 - t2) / 60, 2),
                          "dtw_unconstrained": round((t4 - t3) / 60, 2),
                          "total": round((time.perf_counter() - t0) / 60, 2)}
    results = clean(results)
    T.atomic_write_json(OUT, results)
    log(f"Saved {OUT.relative_to(T.ROOT)}")
    print_summary(results, log)
    return results


def print_summary(r, log=print):
    p = r["primary"]
    log(f"\nPrimary gallery (test + development): {p['queries']} queries, {p['clusters']} clusters; "
        f"floors random {p['floors']['random_Hit@1']:.4f}, genre-only {p['floors']['genre_Hit@1']:.4f}")
    for m in METHODS:
        log(f"  {m}: " + "   ".join(f"{name} {v['estimate']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                                    for name, v in p["metrics"][m].items()))
    log("Holm family (Hit@1, α = 0.05):")
    for h in p["holm"]:
        log(f"  {h['test']:>12}: Δ̂ {h['estimate']:+.3f} [{h['ci95'][0]:+.3f}, {h['ci95'][1]:+.3f}]  "
            f"p {h['p']:.4f}  p_Holm {h['p_holm']:.4f}  {h['decision']}")


if __name__ == "__main__":
    main()
