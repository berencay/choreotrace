"""Retrieval evaluation shared by all methods (PROTOCOL.md §6).

scores: (queries, gallery) matrix, HIGHER = more similar (for DTW pass -distance).
meta:   list of (name, genre, dancer, choreo) for queries and gallery.

Gallery rule: every gallery item of the query's own dancer is removed (the query too).
Positives: remaining items with the same (genre, choreo). Ties: broken by sequence name.
"""
import numpy as np


def evaluate(scores, q_meta, g_meta):
    """Per-query hit@1, hit@5, AP and the two shortcut floors (expected hit@1)."""
    g_name = np.array([m[0] for m in g_meta])
    g_genre = np.array([m[1] for m in g_meta])
    g_dancer = np.array([m[2] for m in g_meta])
    g_choreo = np.array([m[3] for m in g_meta])
    name_rank = np.argsort(np.argsort(g_name))           # tie-break: alphabetical name

    out = {k: [] for k in ("hit1", "hit5", "ap", "floor_random", "floor_genre")}
    for qi, (_, genre, dancer, choreo) in enumerate(q_meta):
        keep = g_dancer != dancer
        pos = (g_genre == genre) & (g_choreo == choreo) & keep
        n_pos = int(pos.sum())
        if n_pos == 0:                                    # protocol: such queries are dropped
            continue
        idx = np.flatnonzero(keep)
        order = idx[np.lexsort((name_rank[idx], -scores[qi, idx]))]
        hits = pos[order]
        out["hit1"].append(float(hits[0]))
        out["hit5"].append(float(hits[:5].any()))
        ranks = np.flatnonzero(hits) + 1                  # 1-based ranks of the positives
        out["ap"].append(float(np.mean(np.arange(1, n_pos + 1) / ranks)))
        out["floor_random"].append(n_pos / keep.sum())
        out["floor_genre"].append(n_pos / (keep & (g_genre == genre)).sum())
    return {k: np.array(v) for k, v in out.items()}


def summary(per_query):
    """Means of the per-query scores."""
    return {"queries": len(per_query["hit1"]),
            "Hit@1": round(float(per_query["hit1"].mean()), 4),
            "Hit@5": round(float(per_query["hit5"].mean()), 4),
            "mAP": round(float(per_query["ap"].mean()), 4),
            "floor_random_Hit@1": round(float(per_query["floor_random"].mean()), 4),
            "floor_genre_Hit@1": round(float(per_query["floor_genre"].mean()), 4)}
