"""DTW correctness on real training pairs and the timing rule (PROTOCOL.md §5).

Training data only. Output: results/dtw_benchmark.json
"""
import json
import time
from pathlib import Path

import numpy as np

from src.dtw import dtw, dtw_reference
from src.pipeline import block_average, load_split, standardise

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "results" / "feature_stats.json"
OUT = ROOT / "results" / "dtw_benchmark.json"
WORKLOAD = 95_468 + 346_758          # validation + primary test pairs (PROTOCOL.md §5)
BUDGET_H = 3.0
LADDER = [("unconstrained, 20 fps", 3, None),
          ("unconstrained, 10 fps", 6, None),
          ("band 10%, 10 fps", 6, 0.10)]


def random_cross_dancer_pairs(train, k, rng):
    pairs = []
    while len(pairs) < k:
        i, j = rng.integers(len(train), size=2)
        if train[i][2] != train[j][2]:                  # different dancers
            pairs.append((i, j))
    return pairs


def main():
    stats = json.loads(STATS.read_text())
    mean, std = np.array(stats["mean"]), np.array(stats["std"])
    train = load_split("train")
    rng = np.random.default_rng(2026)
    report = {"workload_pairs": WORKLOAD, "budget_hours": BUDGET_H, "settings": []}

    seqs = {k: [block_average(standardise(o[4], mean, std), k) for o in train] for k in (3, 6)}
    dtw(seqs[3][0], seqs[3][1])                         # compile once, not timed

    # Correctness: fast vs reference on 20 real training pairs (20 fps)
    check = random_cross_dancer_pairs(train, 20, rng)
    diff = max(abs(dtw(seqs[3][i], seqs[3][j]) - dtw_reference(seqs[3][i], seqs[3][j])) for i, j in check)
    report["max_abs_diff_fast_vs_reference"] = diff
    print(f"Fast vs reference on 20 training pairs: max |diff| = {diff:.2e} (must be < 1e-9)")
    if diff >= 1e-9:
        raise SystemExit("STOP: fast DTW does not match the reference.")

    # Timing ladder: first setting with estimate <= budget
    timing_pairs = random_cross_dancer_pairs(train, 300, rng)
    chosen = None
    for label, k, band_share in LADDER:
        t0 = time.perf_counter()
        for i, j in timing_pairs:
            a, b = seqs[k][i], seqs[k][j]
            dtw(a, b, -1.0 if band_share is None else band_share * max(len(a), len(b)))
        per_pair = (time.perf_counter() - t0) / len(timing_pairs)
        hours = per_pair * WORKLOAD / 3600
        report["settings"].append({"setting": label, "ms_per_pair": round(per_pair * 1e3, 3),
                                   "estimated_hours": round(hours, 3)})
        print(f"{label:24s} {per_pair * 1e3:7.3f} ms/pair -> estimated {hours:.2f} h")
        if hours <= BUDGET_H:
            chosen = label
            break
    report["chosen"] = chosen or "infeasible (all settings exceed the budget)"
    print(f"Chosen: {report['chosen']}")
    OUT.write_text(json.dumps(report, indent=1))
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
