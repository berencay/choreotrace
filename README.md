# ChoreoTrace

Evaluating learned motion representations against DTW for unseen choreography retrieval.

Given a 3D motion sequence of one dancer, the task is to find the same choreography
performed by a different dancer. The query choreographies never appeared in training,
although the dancers did, performing other choreographies. The search gallery also
contains the 70 choreographies used during development. The baseline is dynamic time
warping (DTW), a classical method that aligns two sequences in time before measuring
how far apart they are. It is compared with two learned encoders: an MLP written from
scratch in NumPy and a temporal CNN in PyTorch. On a held-out split of 30 test
choreographies, the correct choreography is ranked first for 64.5% (MLP), 68.2% (DTW)
and 69.7% (CNN) of queries (Hit@1). All three are far above a baseline that only uses
dance genre, but with 30 test choreographies the differences between the three methods
are not statistically significant. The evaluation protocol was committed to git before
any motion data was opened, later changes are logged, and the test set was evaluated
once.

The project was developed under the working title DanceMatch, which is the name used
in `PROTOCOL.md`, `EXPERIMENTS.md` and the code.

## Data and setup

- **Dataset:** AIST++ Basic Dance sequences, using the official 3D joint positions
  (`keypoints3d.zip`) and the official ignore list. After the ignore list, 1,166
  sequences remain: 100 choreographies (10 genres × 10), each danced by the same
  3 dancers of its genre.
- **Split:** our own split by choreography, 60 train / 10 validation / 30 test. It is not
  an official AIST++ benchmark split, so the numbers are not comparable to published
  AIST++ results. No test choreography is seen during training or model selection.
  The dancers are the same in all three parts, so the results are for new
  choreographies, not for new dancers.
- **Query and gallery:** each of the 343 test sequences is used as a query. The gallery
  holds every other test and development sequence except those performed by the query's
  own dancer, so every match comes from someone else. A result is correct if it is the
  same choreography.

## Methods

| | Method | Input | Architecture | Parameters |
|---|---|---|---|---|
| B1 | DTW | variable length, 20 fps | Euclidean frame cost, normalised by the two lengths, 5% warping window | none |
| M1 | MLP (NumPy) | 96 frames × 54, flattened | 5,184 → 512 → ReLU → 128, L2-normalised | 2.72 M |
| M2 | Temporal CNN (PyTorch) | 54 channels × 96 frames | 3 × [Conv1d k=5 → BatchNorm → ReLU] with 64/128/128 channels, max-pool ×2 after blocks 1–2, global average pooling → Linear 128, L2-normalised | 157 k |

All three methods use the same per-frame features: each sequence is rotated to a common
heading and divided by its torso length, then described by 17 joints × 3 coordinates
relative to the root plus 3 values for the root's travel, standardised with training
statistics (`PROTOCOL.md` §4). They differ in how they handle time. DTW keeps each
sequence's own length and aligns the two sequences explicitly; the MLP and CNN see every
sequence resampled to 96 frames.

The MLP's forward and backward pass are written by hand and checked with numerical
gradient tests. Both learned encoders are trained with the same InfoNCE contrastive
loss, where each positive pair is the same choreography danced by two different dancers,
and compare sequences by the cosine similarity of their embeddings. Learning rate,
temperature, rotation augmentation range and training length were chosen with 7-fold
group cross-validation over the 70 development choreographies (Amendment A1); the DTW
window was chosen the same way. The final models were then trained on all 70
development choreographies with 5 seeds; test scores for the learned models are
averaged over the seeds. The selected settings are in `config/final_config.json`.

## Results

Primary gallery: 343 queries, 30 test choreographies. Intervals are 95% choreography-
cluster bootstrap intervals (10,000 resamples).

| Method | Hit@1 | Hit@5 | mAP |
|---|---|---|---|
| DTW | 0.682 [0.544, 0.804] | 0.726 [0.598, 0.838] | 0.525 [0.393, 0.651] |
| MLP | 0.645 [0.518, 0.762] | 0.746 [0.634, 0.844] | 0.537 [0.418, 0.654] |
| CNN | 0.697 [0.609, 0.782] | 0.852 [0.797, 0.903] | 0.599 [0.512, 0.684] |
| Genre-only floor | 0.098 | | |
| Random floor | 0.007 | | |

Hit@1 is the share of queries whose top result is correct, Hit@5 the share with a
correct result in the top five, and mAP the mean average precision over all correct
gallery items. The genre-only floor is the Hit@1 expected from picking at random among
the gallery items of the query's genre.

### Registered tests

Six Hit@1 comparisons were registered before the test run and corrected with Holm's
method (α = 0.05). Only these are tested; everything else below is descriptive.

| Comparison | Difference in Hit@1 | Holm-adjusted p | Decision |
|---|---|---|---|
| MLP − DTW | −0.037 [−0.102, +0.025] | 0.757 | no evidence of a difference |
| CNN − DTW | +0.015 [−0.087, +0.116] | 0.779 | no evidence of a difference |
| CNN − MLP | +0.052 [−0.037, +0.140] | 0.757 | no evidence of a difference |
| MLP − genre floor | +0.547 [+0.420, +0.664] | 0.0006 | above floor |
| CNN − genre floor | +0.599 [+0.511, +0.684] | 0.0006 | above floor |
| DTW − genre floor | +0.584 [+0.446, +0.706] | 0.0006 | above floor |

0.0006 is the smallest Holm-adjusted p-value that 10,000 bootstrap resamples allow.
"No evidence of a difference" does not mean the methods are equivalent: the intervals
are wide because there are only 30 test choreographies. CNN − DTW, for example, is
compatible with anything from about 9 points worse to 12 points better.

### Other observations (descriptive, not tested)

- **Ranking beyond the first result.** The CNN places a correct match in the top five
  more often than DTW (Hit@5 difference +0.127 [+0.031, +0.227]) and the MLP
  (+0.107 [+0.023, +0.197]).
- **Seeds vs. test set.** The Hit@1 standard deviation across seeds is 0.008 (MLP) and
  0.021 (CNN). Most of the uncertainty comes from which choreographies are in the test
  set, not from training randomness.
- **Genres differ a lot.** gJB and gKR are the hardest genres (Hit@1 for MLP / CNN / DTW:
  0.29 / 0.55 / 0.35 and 0.33 / 0.38 / 0.51); gJS is almost solved by all three.
- **DTW window.** The 5% window did not clearly help on test compared with unconstrained
  DTW (+0.020 [−0.034, +0.079]).
- **Shared move names.** Some move names appear in more than one genre. Without the 4
  test choreographies affected by this, the picture is the same: all pairwise Hit@1
  intervals still include zero.
- **Known choreographies in the gallery (post-hoc).** With a test-only gallery, Hit@1 is
  0.855 (CNN), 0.781 (MLP) and 0.755 (DTW). Adding the 70 development choreographies
  lowers it by 0.157, 0.136 and 0.073. One possible explanation is that the learned models
  fit their training choreographies closely and pull new choreographies towards them;
  chance is also possible, as no interval was computed for these drops. This was noticed
  after the test run and is a hypothesis, not a result.

Full numbers: `results/test_results.json`. Every decision and run, in order:
`EXPERIMENTS.md`.

## Limitations

- 30 test choreographies give wide intervals, and percentile intervals with 30 clusters
  may be somewhat too narrow.
- The bootstrap resamples choreographies but not dancers; the 3 dancers shared within
  each genre are a further source of dependence that it does not capture.
- The test dancers also appear in training. Generalisation to unseen dancers is not
  tested.
- Model selection is noisy even with 7-fold cross-validation. The selected learning
  rate, temperature and DTW window all lie on the edge of their grids, and the grids were
  not extended after seeing the results.
- Some preprocessing constants (resampling length, vertical axis, rotation range cap)
  were measured on the original training split, so in six of the seven folds the
  held-out choreographies had contributed to them. This can make the cross-validation
  estimates optimistic; it does not involve the test set.
- The MLP vs. CNN comparison is between two specific architectures of very different
  size, not a general test of whether modelling time helps.
- The genre, name and tempo checks do not rule out every shortcut; recording length,
  overall motion intensity or rhythm could also carry information.
- Only Basic Dance sequences and the AIST++ 3D keypoints are used; results may not carry
  over to other dance styles or to poses estimated from ordinary video.

## Reproducing

### Checking the reported results

The test was run once, from commit `748c2ee` (tag `test-freeze`). Three files record
what was run:

- `results/final_models.json`: the model manifest, with the SHA-256 of every weight
  file, the training settings, the standardisation statistics and the provenance of the
  training run (commit, code and data hashes, package versions).
- `config/final_config.json`: the frozen configuration, with the selected settings of all
  three methods, the model file hashes, and the hashes of the training code, evaluation
  code, folds, QC output, cached features, standardisation and model manifest.
- `results/test_results.json`: the test run's provenance (commit, code and data hashes,
  package versions, and the hashes of the frozen configuration and the test features)
  and every result, including per-query scores and top-five rankings, so the reported
  metrics can be recomputed without the data or the models.

### Rerunning the pipeline

Python 3.13 with the pinned packages:

```bash
pip install -r requirements.txt
```

`data/` is not in this repository. The 3D keypoints are AIST++ annotations, licensed by
Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The choreography
title list comes from the AIST Dance Video Database, whose
[terms of use](https://aistdancedb.ongaaccel.jp/terms_of_use/) ask for an application
form, allow free research use and prohibit redistribution. Download into `data/`:

- [`keypoints3d.zip`](https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip)
- [`ignore_list.txt`](https://github.com/google/aistplusplus_dataset/releases/download/v1.0/ignore_list.txt)
- [`choreo.xlsx`](https://aistdancedb.ongaaccel.jp/data/choreo.xlsx), the official
  choreography title list (move names)

The steps, in order:

```bash
python -m src.check_aistpp --names-from data/keypoints3d.zip --ignore data/ignore_list.txt
sha256sum -c SHA256SUMS                 # the three data files and the rebuilt split
python -m src.qc                        # quality control
python -m src.qc_stage_b                # vertical axis, T, rotation range (training data)
python -m src.pipeline                  # feature cache and standardisation
python -m src.dtw_benchmark             # DTW timing
python -m src.run_dtw_val               # DTW on the original validation split
python -m src.make_folds                # 7-fold cross-validation split
python -m src.run_dtw_cv                # DTW window selection
python -m src.train memorise --model mlp && python -m src.train trial --model mlp
python -m src.grid select --model mlp && python -m src.grid e1 --model mlp
python -m src.train memorise --model cnn && python -m src.train trial --model cnn
python -m src.grid select --model cnn && python -m src.grid e1 --model cnn
python -m src.final train               # final models, seeds 0-4
python -m src.choreo_names data/choreo.xlsx
python -m src.final freeze              # writes config/final_config.json
python -m src.test_eval                 # single test evaluation
```

Several steps refuse to run on uncommitted code or inputs, so commit between steps. The
pipeline is built to evaluate the test set once: `src.final freeze` refuses to overwrite
`config/final_config.json`, and `src.test_eval` refuses to run if
`results/test_results.json` exists or if a model file differs from its hash in
`results/final_models.json`. Model weights are not included, and training is not
guaranteed to be bit-for-bit identical on another machine or PyTorch version. A full
rerun therefore needs its own branch, with the frozen configuration and the test results
removed before freezing again. Its numbers may differ from the ones reported here.

### Git tags

- `protocol-v1`: protocol frozen before any motion data was opened
- `protocol-v2`: Amendment A1 (7-fold group cross-validation, DTW window selection),
  added after the first DTW validation run and before any learned model was trained
- `test-freeze`: final configuration; the commit the test was run from

## Repository layout

```text
PROTOCOL.md        pre-registered protocol, Amendment A1 and deviation log
EXPERIMENTS.md     every decision and run, in order
src/               data checks, QC, DTW, models, training, evaluation
tests/             unit tests, e.g. python -m tests.test_mlp_numpy
splits/            choreography split, cross-validation folds and move names
results/           all run outputs; results/run1_invalid/ is a feasibility check run on
                   an incomplete archive (411 of 1,408 sequences) that was not used for
                   any decision (EXPERIMENTS.md, D1)
config/            frozen final configuration
SHA256SUMS         SHA-256 of the three data files and the split file
```

## References

- R. Li, S. Yang, D. A. Ross, A. Kanazawa. *AI Choreographer: Music Conditioned 3D Dance
  Generation with AIST++.* ICCV 2021.
- S. Tsuchida, S. Fukayama, M. Hamasaki, M. Goto. *AIST Dance Video Database: Multi-genre,
  multi-dancer, and multi-camera database for dance information processing.* ISMIR 2019.
- H. Sakoe, S. Chiba. *Dynamic programming algorithm optimization for spoken word
  recognition.* IEEE Transactions on Acoustics, Speech, and Signal Processing, 1978.
- A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive
  Predictive Coding.* arXiv:1807.03748, 2018.
