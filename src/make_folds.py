"""7-fold group cross-validation over the 70 development choreographies (PROTOCOL.md, A1).

Development = original train + val choreographies (7 per genre). The 30 test choreographies
are untouched. Each fold holds exactly one choreography per genre; fold 0 is the original
validation set, folds 1-6 take the 6 original training choreographies of each genre in a
seeded random order. Uses the split file only (names), no motion data.

Output: splits/cv_folds.json
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "splits" / "choreography_split.json"
OUT = ROOT / "splits" / "cv_folds.json"
SEED = 2026
K = 7


def main():
    split = json.loads(SPLIT.read_text())["assignment"]
    rng = random.Random(SEED)
    folds = {}
    for genre in sorted({k.split("_")[0] for k in split}):
        dev = sorted(k for k, v in split.items() if k.startswith(genre + "_") and v != "test")
        val = [k for k in dev if split[k] == "val"]
        train = [k for k in dev if split[k] == "train"]
        assert len(val) == 1 and len(train) == K - 1, genre
        rng.shuffle(train)
        for fold, key in enumerate(val + train):
            folds[key] = fold
    OUT.write_text(json.dumps({"k": K, "seed": SEED,
                               "rule": "fold 0 = original validation; folds 1-6 = shuffled training",
                               "fold_of_choreography": dict(sorted(folds.items()))}, indent=1))
    sizes = [sum(1 for f in folds.values() if f == i) for i in range(K)]
    print(f"{len(folds)} development choreographies in {K} folds, choreographies per fold: {sizes}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
