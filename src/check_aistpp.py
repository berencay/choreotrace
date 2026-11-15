"""Feasibility check for DanceMatch on AIST++, using sequence NAMES only.

No motion data is opened and no model is trained or evaluated. The script parses
AIST++ sequence names such as  gBR_sBM_cAll_d04_mBR0_ch01  (genre, situation, camera,
dancer, music, choreography), applies the official ignore list, builds the
choreography-level split with a fixed rule, and checks the go / no-go criteria that
were agreed BEFORE running it.

Labels: only Basic Dance (sBM) sequences are used, and a label is (genre, chXX). The same
chXX in two genres is two different labels; the four variations (impressions/tempi) of a
dancer are instances of the same basic move, not identical performances. Advanced dance
(sFM) codes are choreographed per dancer and are excluded.

Assumption under test (criterion 4): within a genre, the basic-dance code chXX names
the same choreography for every dancer. The script cannot verify this from names; it
reports the numbers that hold IF it is true. Criterion 4 is checked separately: the
official choreography title list, plus a visual check of a pre-specified sample.

Input: the official AIST++ keypoints3d.zip (all 1,408 sequences; the release's
motions.zip holds only 411 of them). Names are read from the zip's file list:
  python -m src.check_aistpp --names-from data/keypoints3d.zip --ignore data/ignore_list.txt
A folder of extracted .pkl files also works. Writes results/aistpp_check.json and
splits/choreography_split.json. Exit code: 0 all criteria pass, 1 a criterion fails,
2 the input is unreadable (no decision possible).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^(g[A-Z]{2})_(s[A-Z]{2})_(c\w+?)_(d\d{2})_(m[A-Z]{2}\d)_(ch\d{2})$")
SPLIT_SEED = 2026          # fixed before any data was seen
TEST_PER_GENRE = 3         # choreographies held out for testing in every genre (3, not 2:
                           # with 2, a model that only recognises the genre would already
                           # find the right choreography half of the time)
VAL_PER_GENRE = 1          # choreographies held out for validation in every genre

# Go / no-go thresholds (agreed before running)
MIN_SHARED_CHOREOS = 80        # 1: choreographies (all genres) danced by >= 2 dancers
MIN_TRAIN_CHOREOS = 60         # 2: eligible choreographies left for training
MIN_VAL_CHOREOS = 10           # 2: eligible choreographies for validation (>= 1 per genre)
MIN_TEST_QUERIES = 100         # 3: test queries with a correct match from another dancer
MIN_TRAIN_POS_PAIRS = 500      # contrastive training: cross-dancer positive pairs
MIN_TRAIN_PER_GENRE = 6        # 2c (added 14 Nov, before the binding run): the 3 test /
                               # 1 val / >= 6 train split must hold in EVERY genre
VISUAL_SAMPLE = 5              # 4: training choreographies checked by eye
VIDEO_URL = "https://aistdancedb.ongaaccel.jp/v1.0.0/video/10M/{}.mp4"
AISTPP_SEQUENCES = 1408        # documented size of AIST++ (= splits/all.txt); a smaller
                               # input is a partial copy and no decision is made from it


def input_error(msg: str):
    print(f"INPUT ERROR: {msg} No decision is made from this run.", file=sys.stderr)
    sys.exit(2)


def read_names(source: Path, ignore: Path | None):
    """Sequence names from a folder (any depth) or from the zip's file list (nothing is
    extracted or opened). A truncated zip has no readable file list and stops the run."""
    if not source.exists():
        input_error(f"{source} not found.")
    if source.suffix == ".zip":
        try:
            with zipfile.ZipFile(source) as z:
                stems = [PurePosixPath(n).stem for n in z.namelist() if not n.endswith("/")]
        except zipfile.BadZipFile:
            input_error(f"{source} is incomplete or damaged. Download it again.")
    else:
        stems = [p.stem for p in source.rglob("*")]
    names = sorted({s for s in stems if NAME.match(s)})
    ignored = set()
    if ignore:
        if not ignore.exists():
            input_error(f"ignore list {ignore} not found.")
        ignored = {ln.strip() for ln in ignore.read_text().splitlines() if ln.strip()}
    unparsed = sorted(n for n in ignored if not NAME.match(n))
    kept = [n for n in names if n not in ignored]
    return kept, len(names), len(set(names) & ignored), len(ignored), unparsed


def parse(name: str) -> dict:
    g, s, c, d, m, ch = NAME.match(name).groups()
    return {"name": name, "genre": g, "situation": s, "dancer": d, "music": m, "choreo": ch}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--names-from", type=Path, required=True)
    ap.add_argument("--ignore", type=Path, default=None)
    ap.add_argument("--expected-sequences", type=int, default=AISTPP_SEQUENCES,
                    help="only for tests on mock data")
    a = ap.parse_args()

    names, n_found, n_ignored, n_ignore_lines, unparsed = read_names(a.names_from, a.ignore)
    if n_found != a.expected_sequences:
        input_error(f"{n_found} sequence names found, AIST++ has {a.expected_sequences}. "
                    "This is a partial copy (the release's motions.zip has only 411); "
                    "use keypoints3d.zip.")
    seqs = [parse(n) for n in names]
    basic = [s for s in seqs if s["situation"] == "sBM"]
    print(f"Source: {a.names_from}")
    print(f"Sequences found: {n_found}, ignored: {n_ignored}, kept: {len(seqs)} "
          f"(basic sBM: {len(basic)}, other: {len(seqs) - len(basic)})")
    print(f"Ignore list: {n_ignore_lines} names, {len(unparsed)} not in the expected name format"
          + (f" (e.g. {unparsed[0]})" if unparsed else ""))

    # choreography = (genre, chXX) under the shared-code assumption
    by_choreo = defaultdict(list)
    for s in basic:
        by_choreo[(s["genre"], s["choreo"])].append(s)
    dancers_of = {k: sorted({s["dancer"] for s in v}) for k, v in by_choreo.items()}
    eligible = sorted(k for k, v in dancers_of.items() if len(v) >= 2)

    # fixed choreography-level split, per genre
    rng = random.Random(SPLIT_SEED)
    split = {}
    for genre in sorted({k[0] for k in eligible}):
        chs = sorted(c for g, c in eligible if g == genre)
        rng.shuffle(chs)
        for i, c in enumerate(chs):
            split[f"{genre}_{c}"] = ("test" if i < TEST_PER_GENRE else
                                     "val" if i < TEST_PER_GENRE + VAL_PER_GENRE else "train")

    def part_seqs(part):
        return [s for s in basic if split.get(f"{s['genre']}_{s['choreo']}") == part]

    def answerable(part):
        """Queries with at least one sequence of the same choreography by another dancer."""
        ss = part_seqs(part)
        return sum(any(o["choreo"] == q["choreo"] and o["genre"] == q["genre"]
                       and o["dancer"] != q["dancer"] for o in ss) for q in ss)

    def floors(part):
        """Expected Recall@1 of two shortcut 'models', gallery = other dancers' sequences:
        random over the whole gallery, and random within the query's genre (a model that
        recognises only the genre). Also: other choreographies in the query's genre."""
        ss = part_seqs(part)
        rnd, gen, neg = [], [], []
        for q in ss:
            # per query: P(top-1 correct) = correct items in the gallery / gallery size;
            # a correct item has the same genre AND the same code (same code in another
            # genre is a different choreography)
            gal = [o for o in ss if o["dancer"] != q["dancer"]]
            same_genre = [o for o in gal if o["genre"] == q["genre"]]
            hits = lambda pool: sum(o["genre"] == q["genre"] and o["choreo"] == q["choreo"]
                                    for o in pool)
            if hits(gal):
                rnd.append(hits(gal) / len(gal))
                gen.append(hits(same_genre) / len(same_genre))
                neg.append(len({o["choreo"] for o in same_genre} - {q["choreo"]}))
        mean = lambda v: round(sum(v) / len(v), 4) if v else None
        return {"random_recall_at_1": mean(rnd), "genre_only_recall_at_1": mean(gen),
                "same_genre_negative_choreographies_per_query": mean(neg)}

    def cross_pos_pairs(part):
        ss = part_seqs(part)
        return sum(1 for x, y in itertools.combinations(ss, 2)
                   if x["genre"] == y["genre"] and x["choreo"] == y["choreo"]
                   and x["dancer"] != y["dancer"])

    count = {p: sum(v == p for v in split.values()) for p in ("train", "val", "test")}
    genres_in = {p: len({k.split("_")[0] for k, v in split.items() if v == p})
                 for p in ("train", "val", "test")}
    stats = {
        "sequences_kept": len(seqs), "basic_sequences": len(basic),
        "basic_choreographies": len(by_choreo), "choreographies_with_2plus_dancers": len(eligible),
        "dancers_per_choreography": {f"{g}_{c}": d for (g, c), d in sorted(dancers_of.items())},
        "tempi_per_choreography_and_dancer": {
            f"{g}_{c}_{d}": len({s["music"] for s in v if s["dancer"] == d})
            for (g, c), v in sorted(by_choreo.items()) for d in dancers_of[(g, c)]},
        "split_choreographies": count, "split_genres": genres_in,
        "split_sequences": {p: len(part_seqs(p)) for p in count},
        "test_queries_with_cross_dancer_match": answerable("test"),
        "val_queries_with_cross_dancer_match": answerable("val"),
        "train_cross_dancer_positive_pairs": cross_pos_pairs("train"),
        "test_shortcut_floors": floors("test"),
        "note": "Cross-dancer retrieval on unseen choreographies; the test dancers also appear "
                "in training (on other choreographies), so this is not generalisation to "
                "unseen dancers.",
    }
    genres = sorted({s["genre"] for s in basic})
    n_genres = len(genres)
    per_genre = {}
    for g in genres:
        gs = [s for s in basic if s["genre"] == g]
        per_genre[g] = {
            "dancers": len({s["dancer"] for s in gs}), "sequences": len(gs),
            "codes": len({s["choreo"] for s in gs}),
            "eligible_codes": sum(1 for k in eligible if k[0] == g),
            **{p: sum(1 for k, v in split.items() if v == p and k.startswith(g + "_"))
               for p in ("train", "val", "test")}}
    stats["per_genre"] = per_genre
    split_ok_every_genre = all(
        d["test"] == TEST_PER_GENRE and d["val"] == VAL_PER_GENRE
        and d["train"] >= MIN_TRAIN_PER_GENRE for d in per_genre.values())
    criteria = {
        "1_shared_choreographies>=80": len(eligible) >= MIN_SHARED_CHOREOS,
        "2a_train_choreographies>=60": count["train"] >= MIN_TRAIN_CHOREOS,
        "2b_val_choreographies>=10_and_every_genre": count["val"] >= MIN_VAL_CHOREOS
                                                    and genres_in["val"] == n_genres,
        "2c_split_3test_1val_6train_in_every_genre": split_ok_every_genre,
        "3_test_queries>=100": stats["test_queries_with_cross_dancer_match"] >= MIN_TEST_QUERIES,
        "Q3_train_positive_pairs>=500": stats["train_cross_dancer_positive_pairs"] >= MIN_TRAIN_POS_PAIRS,
    }
    stats["criteria"] = criteria
    stats["criterion_4"] = "not checkable from names: official title list + visual sample check"

    print(f"Genres: {n_genres}  basic choreographies: {len(by_choreo)}  "
          f"with >= 2 dancers: {len(eligible)}")
    print(f"Split (choreographies): {count}  sequences: {stats['split_sequences']}")
    print("Per genre:  genre dancers sequences codes eligible | train val test")
    for g, d in per_genre.items():
        print(f"            {g}  {d['dancers']:>7} {d['sequences']:>9} {d['codes']:>5} "
              f"{d['eligible_codes']:>8} | {d['train']:>5} {d['val']:>3} {d['test']:>4}")
    print(f"Test queries with a match from another dancer: {stats['test_queries_with_cross_dancer_match']}")
    print(f"Validation queries with such a match: {stats['val_queries_with_cross_dancer_match']}")
    print(f"Training cross-dancer positive pairs: {stats['train_cross_dancer_positive_pairs']}")
    fl = stats["test_shortcut_floors"]
    print(f"Test floors (gallery = other dancers): random Recall@1 {fl['random_recall_at_1']}, "
          f"genre-only Recall@1 {fl['genre_only_recall_at_1']}, other choreographies in the "
          f"same genre per query {fl['same_genre_negative_choreographies_per_query']}")
    for k, ok in criteria.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k}")
    print("  ----  4_choreography_identity: check the title list and the visual sample")

    # Visual sample for criterion 4: the first TRAINING choreography (sorted) of each of the
    # first 5 genres (sorted), one front-camera video per dancer. Test choreographies are
    # never part of the sample.
    train_keys = []
    for g in sorted({k.split("_")[0] for k, v in split.items() if v == "train"})[:VISUAL_SAMPLE]:
        train_keys.append(sorted(k for k, v in split.items() if v == "train" and k.startswith(g))[0])
    url = lambda n: VIDEO_URL.format(n.replace("_cAll_", "_c01_"))
    sample = {}
    for key in train_keys:
        g, c = key.split("_")
        firsts = {}
        for s in sorted(by_choreo[(g, c)], key=lambda s: (s["dancer"], s["music"])):
            firsts.setdefault(s["dancer"], s["name"])
        # contrast: the next training code in the same genre, same dancer as the first video
        others = sorted(k for k, v in split.items() if v == "train" and k.startswith(g) and k != key)
        first_dancer = next(iter(firsts))
        contrast = None
        if others:
            g2, c2 = others[0].split("_")
            cands = sorted((s for s in by_choreo[(g2, c2)] if s["dancer"] == first_dancer),
                           key=lambda s: s["music"]) or sorted(by_choreo[(g2, c2)], key=lambda s: s["name"])
            contrast = {"code": others[0], "video": url(cands[0]["name"])}
        sample[key] = {"same_code_other_dancers": [url(n) for n in firsts.values()],
                       "different_code_same_genre": contrast}
    stats["visual_sample"] = sample
    print(f"\nCriterion 4, visual check ({len(sample)} training choreographies, 5 genres).")
    print("  (a) Do the videos under 'same code' show the same movement sequence?")
    print("  (b) Does the 'different code' video show a clearly different sequence?")
    for key, v in sample.items():
        print(f"  {key}  same code:")
        for u in v["same_code_other_dancers"]:
            print(f"    {u}")
        if v["different_code_same_genre"]:
            print(f"  {key}  different code ({v['different_code_same_genre']['code']}):")
            print(f"    {v['different_code_same_genre']['video']}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "splits").mkdir(exist_ok=True)
    (ROOT / "results" / "aistpp_check.json").write_text(json.dumps(stats, indent=2))
    (ROOT / "splits" / "choreography_split.json").write_text(json.dumps(
        {"seed": SPLIT_SEED, "test_per_genre": TEST_PER_GENRE, "val_per_genre": VAL_PER_GENRE,
         "assignment": dict(sorted(split.items()))}, indent=2))
    print("Saved results/aistpp_check.json and splits/choreography_split.json")
    return 0 if all(criteria.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
