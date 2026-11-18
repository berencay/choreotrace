# DanceMatch: performer-invariant choreography retrieval (AIST++)

**Status: test evaluated once (T1, 18 Nov 2026)** under protocol v2 (v1 + Amendment A1), configuration frozen at tag `test-freeze`. Primary result (Hit@1, 343 test queries, 30 unseen choreographies): DTW 0.682, NumPy MLP 0.645, temporal CNN 0.697; all three far above the genre-only shortcut floor (0.098), and no evidence of a difference between them (Holm-adjusted p ≥ 0.75). Full results, including secondary metrics and sensitivity analyses: `EXPERIMENTS.md` (T1 result) and `results/test_results.json`. Decisions and runs: `EXPERIMENTS.md`.

## Step 1: feasibility check (names only)

1. Read and accept the AIST Dance Video Database terms of use:
   https://aistdancedb.ongaaccel.jp/terms_of_use/
2. Download into `data/` the official AIST++ 3D keypoints (876 MB) and ignore list:
   - https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip
   - https://github.com/google/aistplusplus_dataset/releases/download/v1.0/ignore_list.txt
3. Run:

```bash
python -m src.check_aistpp --names-from data/keypoints3d.zip --ignore data/ignore_list.txt
```

The script reads sequence names from the zip's file list (nothing is extracted or opened),
builds the choreography-level split with a fixed seed, checks the go / no-go criteria and
prints video links for a visual check of choreography identity (criterion 4), drawn from
training choreographies only. Exit code 0: all criteria pass; 1: a criterion fails;
2: the input is unreadable or partial, so no decision is made.

## Decision log

- **Rule (fixed before any run):** if any criterion fails on the complete data, DanceMatch
  is dropped for the makam project; thresholds are never changed after a run.
- **14 Nov 2026, run 1: invalid, no decision.** Input was the release's `motions.zip`, which
  holds only 411 of the 1,408 AIST++ sequences (383 sBM, 28 sFM; 78.7 MB, not the 306 MB
  the download page states). Thresholds unchanged.
- **14 Nov 2026, changes before the binding run** (decided from file lists only; no
  criterion was computed on the complete data):
  - Data source: `keypoints3d.zip`. Its file list has all 1,408 sequences and equals the
    official `splits/all.txt`; the 45 names in `ignore_list.txt` all belong to it. Models
    will therefore use 3D joint positions, since SMPL motions exist for only 411 sequences.
  - Input guard: a run on fewer or more than 1,408 names stops with exit code 2.
  - Bug fix: the random Recall@1 floor counted the same code in another genre as a correct
    match; it now requires the same genre and code (the genre-only floor was unaffected).
    Floors are computed per query (correct gallery items / gallery size), then averaged.
  - Added criterion 2c (stricter, cannot turn a failure into a pass): the
    3 test / 1 validation / >= 6 training split must hold in every genre.
  - Per-genre table: dancers, sequences, codes, eligible codes, train / val / test.
- **14 Nov 2026, mirror not used:** the Hugging Face copy `yeok/danceba` (SMPL motions,
  reported 1,365 files) has no licence file, dataset card or source revision, and its file
  list could not be verified; the official `keypoints3d.zip` already holds all 1,408.
- **14 Nov 2026, binding run** on the official `keypoints3d.zip` file list with
  `ignore_list.txt` (1,408 found, 45 ignored, 1,166 sBM kept): criteria 1, 2a, 2b, 2c, 3
  and Q3 PASS. 100 choreographies, all danced by 3 dancers; split 60 / 10 / 30;
  343 test queries; 2,749 training pairs; test floors: random Recall@1 0.0231,
  genre-only 0.3332 (genre + music id 0.3324, so tempo adds no shortcut).
  Reproduced identically on Beren's Mac from the downloaded `keypoints3d.zip`.
- **15 Nov 2026, criterion 4 PASS** (rule fixed before checking: one shared list per genre
  AND 5/5 groups same in (a) AND 5/5 different in (b)).
  - Title list `choreo.xlsx`: one sheet, columns GENRE / CHOREOGRAPHY / NAME, 100 rows,
    exactly ch01–ch10 per genre, no dancer column.
  - Visual check (Beren): gBR_ch02 twist, gHO_ch01 loose legs, gJB_ch01 chaînés,
    gJS_ch01 positions des bras, gKR_ch01 stomp: same move for all 3 dancers; each
    different-code video showed a different move.
  - Found: 8 move names occur in more than one genre; handled in PROTOCOL.md.
- **15 Nov 2026, PROTOCOL.md frozen as v1** (git tag `protocol-v1`) before any motion file was opened. Experiment log: `EXPERIMENTS.md`.
- **16 Nov 2026, protocol v2** (git tag `protocol-v2`): Amendment A1 adopted before any learned model was trained (see PROTOCOL.md, deviation log).
