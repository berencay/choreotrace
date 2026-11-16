"""DTW baseline (B1) on VALIDATION: queries = validation, gallery = validation + training.

Setting from results/dtw_benchmark.json. Output: results/dtw_val.json
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.dtw import dtw_matrix
from src.evaluate import evaluate, summary
from src.pipeline import block_average, load_split, standardise

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "results" / "feature_stats.json"
BENCH = ROOT / "results" / "dtw_benchmark.json"
OUT = ROOT / "results" / "dtw_val.json"
SETTINGS = {"unconstrained, 20 fps": (3, None), "unconstrained, 10 fps": (6, None),
            "band 10%, 10 fps": (6, 0.10)}


def main():
    setting = json.loads(BENCH.read_text())["chosen"]
    k, band_share = SETTINGS[setting]
    stats = json.loads(STATS.read_text())
    mean, std = np.array(stats["mean"]), np.array(stats["std"])

    train, val = load_split("train"), load_split("val")
    gallery = val + train
    prep = lambda o: block_average(standardise(o[4], mean, std), k)
    q_seq, g_seq = [prep(o) for o in val], [prep(o) for o in gallery]

    t0 = time.perf_counter()
    if band_share is None:
        dist = dtw_matrix(q_seq, g_seq)
    else:
        from src.dtw import dtw
        dist = np.array([[dtw(q, g, band_share * max(len(q), len(g))) for g in g_seq] for q in q_seq])
    minutes = (time.perf_counter() - t0) / 60

    per_query = evaluate(-dist, [o[:4] for o in val], [o[:4] for o in gallery])
    result = summary(per_query)
    by_genre = defaultdict(list)
    for o, h in zip(val, per_query["hit1"]):
        by_genre[o[1]].append(h)
    result.update({"setting": setting, "minutes": round(minutes, 2),
                   "Hit@1_by_genre": {g: round(float(np.mean(v)), 3) for g, v in sorted(by_genre.items())},
                   "label": "validation (used for selection)"})
    OUT.write_text(json.dumps(result, indent=1))

    print(f"DTW ({setting}) on validation: {len(q_seq)} queries x {len(g_seq)} gallery, {minutes:.1f} min")
    print(f"  Hit@1 {result['Hit@1']}   Hit@5 {result['Hit@5']}   mAP {result['mAP']}")
    print(f"  floors: random {result['floor_random_Hit@1']}, genre-only {result['floor_genre_Hit@1']} "
          f"(protocol, pre-QC: 0.0101 and 0.146)")
    print(f"  Hit@1 by genre: {result['Hit@1_by_genre']}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
