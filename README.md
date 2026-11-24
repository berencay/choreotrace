# ChoreoTrace: unseen choreography retrieval on AIST++

Given a 3D motion sequence of one dancer, can a model find the same choreography danced
by someone else, if that choreography never appeared in training? This repository
compares two learned encoders, an MLP with backpropagation written by hand in NumPy and
a temporal CNN in PyTorch, with dynamic time warping (DTW), a classical method that
aligns two sequences in time before comparing them. On 30 held-out choreographies, the
correct choreography is ranked first for 64.5% (MLP), 68.2% (DTW) and 69.7% (CNN) of
queries. All three are far above a baseline that only knows the dance genre, but the
differences between them are not statistically significant. The evaluation protocol was
committed to git before any motion data was opened, and the test set was evaluated once.

## Pipeline

1. Data. AIST++ Basic Dance, using the smoothed 3D keypoints (`keypoints3d_optim`, COCO
   17 joints, 60 fps) and the official ignore list. That leaves 1,166 sequences of 100
   choreographies: 10 genres with 10 choreographies each, all danced by the same 3
   dancers within a genre.
2. Split. The split is by choreography: 60 train, 10 validation, 30 test. It was made for
   this project and is not an official AIST++ benchmark, so the numbers are not
   comparable to published AIST++ results. Test choreographies are never used for
   training or model selection. The dancers are the same in every split, so the results
   are about new choreographies, not new dancers.
3. Features. Each sequence is centred on the hips, rotated to a common heading and
   divided by its torso length. A frame is then 17 joints × 3 coordinates plus 3 values
   for how far the dancer has travelled, 54 features in total, standardised with training
   statistics.
4. Methods.
   - DTW on the full-length sequences at 20 fps, with a Euclidean frame cost and a 5%
     warping window.
   - MLP in NumPy. Forward and backward passes are written by hand and checked against
     numerical gradients. The input is the sequence resampled to 96 frames and
     flattened: 5,184 → 512 → ReLU → 128, about 2.72M parameters.
   - Temporal CNN in PyTorch: three Conv1d blocks (kernel 5, BatchNorm, ReLU; 64, 128 and
     128 channels) with max-pooling after the first two, then global average pooling
     over time and a linear layer to 128. About 157k parameters.

   Both encoders are trained with the InfoNCE contrastive loss. A positive pair is the
   same choreography danced by two different dancers, and sequences are compared by the
   cosine similarity of their L2-normalised embeddings.
5. Model selection. Learning rate, temperature, rotation augmentation and training
   length were chosen by 7-fold group cross-validation over the 70 development
   choreographies (train and validation together). The DTW window was chosen the same
   way. The final models were trained on all 70 with five seeds; the chosen settings are
   in `config/final_config.json`.
6. Evaluation. Each of the 343 test sequences is used as a query. The gallery holds every
   other sequence, including the 70 development choreographies, except those of the
   query's own dancer. Hit@1 is the primary metric, Hit@5 and mAP are secondary, and the
   learned models' scores are averaged over the five seeds. Intervals come from a
   bootstrap over the 30 test choreographies (10,000 resamples), and the six registered
   Hit@1 comparisons are corrected with Holm's method.

## Results

| Method | Hit@1 | Hit@5 | mAP |
|---|---|---|---|
| DTW | 0.682 [0.544, 0.804] | 0.726 [0.598, 0.838] | 0.525 [0.393, 0.651] |
| MLP | 0.645 [0.518, 0.762] | 0.746 [0.634, 0.844] | 0.537 [0.418, 0.654] |
| CNN | 0.697 [0.609, 0.782] | 0.852 [0.797, 0.903] | 0.599 [0.512, 0.684] |
| Genre-only baseline | 0.098 | | |
| Random | 0.007 | | |

Brackets are 95% bootstrap intervals. Hit@1 is the share of queries whose first result
is correct, Hit@5 the share with a correct result in the top five. The genre-only
baseline picks at random among the gallery items of the query's genre.

**None of the pairwise differences in Hit@1 is significant.** MLP − DTW is −0.037
[−0.102, +0.025], CNN − DTW is +0.015 [−0.087, +0.116] and CNN − MLP is +0.052
[−0.037, +0.140], with Holm-adjusted p-values between 0.757 and 0.779. All three methods
beat the genre-only baseline by 0.55 to 0.60 (Holm-adjusted p = 0.0006, the smallest
value 10,000 resamples allow). This does not mean the methods are equivalent. With 30
test choreographies the intervals are wide: CNN − DTW is compatible with anything from
about 9 points worse to 12 points better.

Other observations, which were not tested:

- The CNN puts a correct match in the top five more often than DTW (Hit@5 +0.127
  [+0.031, +0.227]) and the MLP (+0.107 [+0.023, +0.197]).
- Seeds matter little. The Hit@1 standard deviation across seeds is 0.008 for the MLP
  and 0.021 for the CNN, so most of the uncertainty comes from which choreographies
  ended up in the test set.
- Genres differ a lot. Ballet Jazz (gJB) and Krump (gKR) are the hardest for all three
  methods, with Hit@1 between 0.29 and 0.55; Street Jazz (gJS) is almost solved.
- The 5% DTW window was the best setting in cross-validation but gave no clear gain on
  test over unconstrained DTW (+0.020 [−0.034, +0.079]).
- Four test choreographies share a move name with a choreography of another genre.
  Leaving them out changes nothing: all pairwise Hit@1 intervals still include zero.
- With a gallery of test sequences only, Hit@1 is 0.855 (CNN), 0.781 (MLP) and 0.755
  (DTW). Adding the 70 development choreographies costs the learned models more (0.157
  and 0.136) than DTW (0.073). One explanation is that the encoders fit their training
  choreographies tightly and pull new ones towards them. This was noticed after the test
  run, has no interval and could be chance.

Every number is in `results/test_results.json`, together with the top-five ranking of
each query.

## A note on the evaluation

The setup was written down before any results existed. `PROTOCOL.md` was committed (tag
`protocol-v1`) before any motion file was opened. Later changes are logged in its
deviation log and in `EXPERIMENTS.md`; the main one, 7-fold cross-validation with DTW
window selection (tag `protocol-v2`), was added after the first DTW validation run and
before any learned model was trained. The code kept the test set locked until the final
configuration was committed (tag `test-freeze`, commit `748c2ee`), and the test was then
run once. `results/run1_invalid/` is a feasibility check on an incomplete download and
was not used for any decision.

Limitations:

- 30 test choreographies give wide intervals, and with only 30 clusters the bootstrap
  intervals may still be somewhat too narrow.
- The bootstrap does not account for the 3 dancers shared within each genre.
- Test dancers also appear in training, so generalisation to new dancers is not tested.
- Model selection is noisy. The chosen learning rate, temperature and DTW window all sit
  at the edge of their grids, and the grids were not extended after seeing the results.
- The resampling length, vertical axis and rotation cap were measured on the original
  training split, so in six of the seven folds the held-out choreographies contributed to
  them. This can make cross-validation scores optimistic; the test set is not affected.
- MLP against CNN compares two specific architectures of very different size, not
  whether modelling time helps in general.
- The genre, name and tempo checks do not rule out every shortcut. Recording length,
  motion intensity or rhythm could also carry information.

## Setup

Python 3.13:

```bash
pip install -r requirements.txt
```

`data/` is not in this repository. The 3D keypoints are AIST++ annotations, licensed by
Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The move names
come from the AIST Dance Video Database, whose
[terms of use](https://aistdancedb.ongaaccel.jp/terms_of_use/) ask for an application
form, allow free research use and prohibit redistribution. Download into `data/`:

- [`keypoints3d.zip`](https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip)
- [`ignore_list.txt`](https://github.com/google/aistplusplus_dataset/releases/download/v1.0/ignore_list.txt)
- [`choreo.xlsx`](https://aistdancedb.ongaaccel.jp/data/choreo.xlsx)

Then run the steps in order:

```bash
python -m src.check_aistpp --names-from data/keypoints3d.zip --ignore data/ignore_list.txt
sha256sum -c SHA256SUMS                 # data files and the rebuilt split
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

Several steps refuse to run on uncommitted code, so commit between steps. The scripts
are built to evaluate the test set once: `src.final freeze` will not overwrite
`config/final_config.json`, and `src.test_eval` stops if `results/test_results.json`
already exists or if a model file does not match its hash in `results/final_models.json`.
Model weights are not included, and training is not guaranteed to be bit-for-bit
identical on another machine or PyTorch version. A full rerun therefore needs its own
branch with the frozen configuration and test results removed, and its numbers may
differ from the ones above. Unit tests run with, for example,
`python -m tests.test_mlp_numpy`.

## Future work

- Test on new dancers with a dancer-disjoint split.
- Check the gallery observation above on validation data, as a registered experiment.
- Use poses estimated from ordinary single-camera video. That is a different kind of
  data and would need its own protocol.
- A small demo that runs the frozen models on any test query.

## Acknowledgements

The motion data comes from AIST++ (R. Li, S. Yang, D. A. Ross and A. Kanazawa, *AI
Choreographer: Music Conditioned 3D Dance Generation with AIST++*, ICCV 2021), built on
the AIST Dance Video Database (S. Tsuchida, S. Fukayama, M. Hamasaki and M. Goto, *AIST
Dance Video Database: Multi-genre, multi-dancer, and multi-camera database for dance
information processing*, ISMIR 2019). Please cite both and check their terms if you use
the data. The DTW formulation follows H. Sakoe and S. Chiba (IEEE Transactions on
Acoustics, Speech, and Signal Processing, 1978), and InfoNCE follows A. van den Oord,
Y. Li and O. Vinyals, *Representation Learning with Contrastive Predictive Coding*
(arXiv:1807.03748, 2018).
