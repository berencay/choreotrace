"""DTW (B1) window selection on the 7 cross-validation folds (PROTOCOL.md, A1; E2c).

DTW learns no weights, but two things depend on data:
- the per-feature standardisation (how much each feature counts in the distance): refitted
  in every fold on that fold's 60 training choreographies only;
- the warping window w, DTW's main setting: chosen here, like the learned models' settings.

Grid (fixed before any run): w = 5%, 10%, 20% of the longer sequence, or unconstrained.
The band is centred on the length-scaled diagonal (normalised time), so sequences of
different length always keep a valid path; this is unit-tested and checked again below.
20 fps for every window (O5). Fold f: queries = fold f, gallery = all 70 development
choreographies (evaluate() drops the query's own dancer).
Selection: highest mean mAP over the 7 folds; on a tie the smaller window (UCR rule).
Check: fold 0, unconstrained, uses exactly the original training set, so it must
reproduce dtw_val.json.
Output: results/dtw_cv.json
"""
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.dtw import band_radius, dtw, path_exists
from src.evaluate import evaluate, summary
from src.pipeline import block_average, fit_standardisation_6dp, load_split, standardise

ROOT = Path(__file__).resolve().parent.parent
FOLDS = ROOT / "splits" / "cv_folds.json"
VAL_RESULT = ROOT / "results" / "dtw_val.json"
OUT = ROOT / "results" / "dtw_cv.json"
BLOCK = 3                                                  # 60 fps -> 20 fps
WINDOWS = {"5%": 0.05, "10%": 0.10, "20%": 0.20, "unconstrained": None}   # small -> large
METRICS = ("Hit@1", "Hit@5", "mAP")


@lru_cache(maxsize=None)
def checked_radius(n, m, share):
    """Band radius for lengths n, m; stops the run if the band has no valid path.
    Cached: there are only a few hundred distinct lengths."""
    r = band_radius(n, m, share)
    if not path_exists(n, m, r):
        raise RuntimeError(f"no valid path: lengths {n}, {m}, window {share}")
    return r


def distances(q_seq, g_seq, share):
    out = np.empty((len(q_seq), len(g_seq)))
    for i, a in enumerate(q_seq):
        for j, b in enumerate(g_seq):
            out[i, j] = dtw(a, b, checked_radius(len(a), len(b), share))
    if not np.isfinite(out).all():
        raise RuntimeError("non-finite DTW distance")
    return out


def main():
    folds = json.loads(FOLDS.read_text())
    fold_of = folds["fold_of_choreography"]
    dev = load_split("val") + load_split("train")
    fold = np.array([fold_of[f"{o[1]}_{o[3]}"] for o in dev])
    meta = [o[:4] for o in dev]

    res = {w: {} for w in WINDOWS}
    for f in range(folds["k"]):
        train = [o for o, g in zip(dev, fold) if g != f]
        mean, std, _ = fit_standardisation_6dp(train)       # this fold's training only
        seq = [block_average(standardise(o[4], mean, std), BLOCK) for o in dev]
        q = np.flatnonzero(fold == f)
        for w, share in WINDOWS.items():
            t0 = time.perf_counter()
            dist = distances([seq[i] for i in q], seq, share)
            r = summary(evaluate(-dist, [meta[i] for i in q], meta))
            r["minutes"] = round((time.perf_counter() - t0) / 60, 2)
            res[w][str(f)] = r
            print(f"fold {f}  window {w:>13}:  Hit@1 {r['Hit@1']:.4f}  Hit@5 {r['Hit@5']:.4f}  "
                  f"mAP {r['mAP']:.4f}  ({r['minutes']} min)", flush=True)
        if f == 0 and VAL_RESULT.exists():
            v1, r = json.loads(VAL_RESULT.read_text()), res["unconstrained"]["0"]
            same = all(v1[m] == r[m] for m in METRICS)
            print("  check: fold 0 unconstrained = dtw_val.json" if same else
                  f"  CHECK FAILED: dtw_val.json has {[v1[m] for m in METRICS]}", flush=True)
            if not same:
                raise SystemExit(1)

    out = {"label": "validation (used for selection of the DTW window)", "windows": {}}
    for w in WINDOWS:
        out["windows"][w] = {"folds": res[w]}
        for m in METRICS:
            v = np.array([res[w][str(f)][m] for f in range(folds["k"])])
            out["windows"][w][m] = {"mean": round(float(v.mean()), 4),
                                    "sd": round(float(v.std(ddof=1)), 4)}
    best = max(WINDOWS, key=lambda w: (out["windows"][w]["mAP"]["mean"],
                                       -list(WINDOWS).index(w)))   # tie -> smaller window
    out["chosen_window"] = best
    OUT.write_text(json.dumps(out, indent=1))

    print("\n7-fold mean ± SD")
    for w in WINDOWS:
        print(f"  {w:>13}: " + "   ".join(
            f"{m} {out['windows'][w][m]['mean']:.4f} ± {out['windows'][w][m]['sd']:.4f}"
            for m in METRICS))
    print(f"Chosen window (highest mean mAP): {best}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
