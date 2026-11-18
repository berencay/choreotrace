# DanceMatch protocol — v1 (frozen 15 Nov 2026) + amendment A1 (protocol-v2, 15 Nov 2026)

Written 15 Nov 2026, after the feasibility check passed and **before any motion data
was opened**. Frozen as v1 by the git commit tagged `protocol-v1`. From now on, every
change goes into the deviation log at the end, with date and reason. The split
(`splits/choreography_split.json`) and the feasibility thresholds are not changed by
this document. All counts and floors below are **pre-QC**; they are recomputed after QC
(§3) and reported.

## Core rules (one-page summary; the sections below are the detail)

1. **Test set:** opened once, at the end, after the final configuration is committed.
   The loader refuses test data before that. No method is changed after seeing a test
   result.
2. **Decisions:** made on validation (learning rate and τ grid, checkpoints), or on
   training data by a rule fixed here (QC, axis, T, rotation range). Everything else is
   a stated design choice, not claimed to be optimal (Appendix A).
3. **Log:** every decision and experiment goes into `EXPERIMENTS.md` with date and
   basis. Any change after v1 goes into the deviation log at the end of this file.
4. **Task and claim:** cross-dancer retrieval of unseen choreographies. Primary metric:
   Hit@1 on the test + train gallery. Methods: DTW, NumPy MLP, temporal CNN, compared
   with paired choreography-cluster bootstrap and Holm.

## 1. Question and claim

**Task.** The query is a 3D keypoint sequence of a basic move performed by one dancer.
The system must retrieve, from a gallery, a sequence of the **same choreography**
(genre, code) performed by a **different dancer**.

**Claim scope.** The test choreographies are never seen in training. The test dancers
*do* appear in training, dancing other choreographies. Four of the 30 test
choreographies share a step **name** with a training choreography of another genre
(§2).
- Allowed wording: "cross-dancer retrieval of choreographies unseen in training".
- Not allowed: "generalisation to unseen dancers".

**Research questions** (the metric, Hit@1, is defined in §6).
- **RQ1:** Do learned encoders (NumPy MLP, temporal CNN) trained with a contrastive loss
  beat a DTW baseline on test Hit@1?
- **RQ2:** Which of two specific encoder designs works better under the same
  contrastive training?
  - The **MLP** is *position-specific*: every time step has its own weights, so it
    encodes absolute timing.
  - The **CNN** is *locally temporal and shift-invariant*: convolutions see 32-frame
    windows (its receptive field), and global average pooling discards where in the
    sequence a pattern occurs.

  The two also differ in size: about 0.16M vs roughly 2–7M parameters, depending on T
  (§3). RQ2 therefore compares these two architectures as specified. It does **not**
  isolate the effect of "modelling time".

  Global average pooling is kept on purpose. A basic dance repeats one move, and start
  offset and number of repetitions differ between performances (§4). Shift invariance
  suits that. Fixed-bin temporal pooling was considered and not adopted.
- **RQ3:** Does each method clear the genre-only shortcut floor?

**Decision rule.** "A beats B" means the Holm-adjusted p < 0.05 (§6) **and** Δ̂ > 0.
Otherwise the result is reported as "no evidence of a difference", never as
"equivalent".

## 2. Data (fixed by the feasibility check)

| Item | Value |
|---|---|
| Source | Official AIST++ v1.0 release `keypoints3d.zip` (1,408 sequences = `splits/all.txt`) + official `ignore_list.txt` (45 names) |
| SHA-256 | Authoritative copy: `SHA256SUMS` in the repo. keypoints3d.zip `8b2a3bfcea233b8d1859a0dc93c7800a8f9e832136ef6828d0b3ddff640ddcfd` · ignore_list.txt `be44c54baa91a1aff18306da2f3fc44abd1adfbb32317ac9f9b1362685415339` · choreography_split.json `be91f0b779029b2218b2d4a84b3c33b9d1f006f38a2152478d3ce93c660a17a2` · choreo.xlsx `b55f8ddba18294985101cd8a6e9034a661a9acecd34060429e673f50ba596fe0`. The last three were also reproduced independently from separate copies |
| Units | Basic Dance (sBM) only, after the ignore list: 1,166 sequences, 10 genres × 3 dancers × 10 codes |
| Label | (genre, chXX). Codes follow the official title list `choreo.xlsx`: one shared ch01–ch10 list per genre |
| Split | `splits/choreography_split.json` (seed 2026). Per genre: 6 train / 1 val / 3 test choreographies. Totals: 60 / 10 / 30 choreographies, 703 / 120 / 343 sequences |
| Within-class variation | 3 dancers × up to 4 impression variations (intense, loose, hard, soft), each to a different music tempo |
| Annotation used | `keypoints3d_optim` (COCO 17 joints, 60 fps, temporally smoothed). If the files do not contain this key in the documented (N, 17, 3) form, work **stops and is reported**; there is no silent switch to `keypoints3d` |

**Known caveat.** Eight move names occur in more than one genre. Four test choreographies
share a name with a training choreography of another genre: gHO_ch02 and gJS_ch08
(paddbre), gMH_ch06 (slide) and gLH_ch10 (walk). gHO_ch02 and gJS_ch08 are both in the
test set. Labels stay (genre, code), as agreed; see the sensitivity analysis in §6.

**Terminology note.** The feasibility check printed "Recall@1" for its floors. Those
values are expected **Hit@1** as defined in §6; only the name changes.

## 3. Quality control (decided before opening any file)

QC checks file integrity on every split. For validation and test it produces counts
only: no embeddings and no distances are computed at this stage. A joint is **invalid in
a frame** if any of its coordinates is NaN or inf.

**Stage A: every sequence, every split, in this order.** Each exclusion is counted by
reason and by split.

1. **Structure.** The file must contain `keypoints3d_optim` with shape (N, 17, 3) and
   N ≥ 120 (2 s). Otherwise the sequence is excluded.
2. **Joint missing throughout.** If any joint is invalid in every frame, the sequence is
   excluded. There is no imputation from other joints.
3. **Start and end.** Leading and trailing frames in which any joint is invalid are
   trimmed. These gaps cannot be interpolated. If trimming removes more than 10% of the
   original frames, or leaves fewer than 120, the sequence is excluded.
4. **Interior gaps.** Each joint is filled by linear interpolation over time. The
   sequence is excluded if any single gap is longer than 30 frames (0.5 s), or if
   invalid joint-frames make up more than 10% of the joint-frames in the trimmed
   sequence.

**Stage B: training sequences that passed Stage A.** All values are recorded.

5. **Vertical axis.** The mean ankle-to-nose vector is computed over all training frames
   (ankle = midpoint of COCO joints 15 and 16). The vertical axis is the coordinate axis
   carrying at least 90% of its norm, and its sign gives "up". If no axis reaches 90%,
   stop and report; do not guess.
6. **Units** are read from the median torso length, which is about 50 for centimetres
   and about 0.5 for metres. This is reported only.
7. **Resampling length T** for §4. Training sequences only.
   - **Durations** are reported in seconds: minimum, 10th percentile, median, 90th
     percentile and maximum.
   - **Candidates:** T ∈ {64, 96, 128, …, 256}. 64 is the lower bound, 256 the
     computational upper bound.
   - **Spectral check (signal analysis).** For each training sequence:
     - take the joint velocities (frame-to-frame differences of the canonical
       coordinates, §4);
     - compute their power spectrum, summed over all 54 features;
     - compute the share of motion energy above that sequence's Nyquist frequency
       under T, i.e. T ÷ (2 × duration) Hz.
   - **Rule.** T is the smallest candidate for which the median of that share over
     training sequences is ≤ 5%. In other words, the median sequence keeps at least 95%
     of its motion energy, the usual "95% energy bandwidth" convention. If no candidate
     passes, T = 256 and the shortfall is reported.
   - **DTW frame rate.** The same energy share is reported for 20 fps (Nyquist 10 Hz)
     and 10 fps (5 Hz). This is descriptive; the DTW rate itself is set by timing (§5).
   - **Reported:** the final T, the effective frames per second it gives at the 10th,
     50th and 90th duration percentiles, and the energy share above Nyquist at those
     percentiles.
   - **Computational limit:** T ≤ 256. At most 256 × 54 = 13,824 MLP inputs, about
     7.1M parameters.
8. **Heading diagnostics and rotation range.** These use the reliability measure R from
   §4.
   - Reported: the distribution of R over the first 0.5 s, and the distribution of
     initial headings in the world frame.
   - **Rotation range a** for augmentation (§5). Take the training sequences whose
     windows 0–0.5 s and 0.5–1.0 s both have R ≥ 0.9. For each, measure the angle
     between the headings of the two windows. a is the 95th percentile of that angle,
     capped at 30°.
   - In this way the augmentation imitates the heading noise actually measured, not an
     assumed one. If a < 1°, rotation augmentation is switched off.
9. **Duration against music ID** is reported descriptively. It shows how far resampling
   can equalise performances and is not used to change anything.

**Stage C: every sequence, every split.**

10. **Normalisation denominators** (see §4):
   - **Scale.** If the median torso length is non-finite or ≤ 0, the sequence is
     excluded. If it lies outside 0.5–2× the training median, the sequence is also
     excluded, since that indicates a reconstruction failure.
   - **Heading.** If the reliability R over the first 0.5 s is below 0.9 (§4), no
     rotation is applied: the sequence stays in the world frame. It is flagged but kept.
     This is the deterministic fallback. AIST dancers face the front camera, so the
     world frame is itself a reasonable reference.
   - **Feature standard deviation.** If a feature's training standard deviation is below
     1e-8, its standard deviation is set to 1. The feature is then only centred.

**After QC.**
11. The split assignment does not change: choreographies keep their split, and only
    sequences are removed.
12. A query with no cross-dancer positive left in its gallery is dropped and counted.
13. The feasibility check is re-run on the names that passed QC, with the **same
    thresholds**. If a criterion now fails, the original no-go rule applies.
14. The counts, pair numbers and floors in §5 and §6 are recomputed and reported.

## 4. Representation (identical for all methods)

For each frame:
- **Root** = midpoint of the hips (COCO joints 11 and 12). All 17 joints are expressed
  relative to the root.
- **Heading.** One rotation per sequence, about the vertical axis.
  - It turns the mean horizontal hip direction (COCO 12 − COCO 11) over the **first
    0.5 s** to point along +x.
  - Why not the whole sequence: turning moves (chaînés, swirl, twirl) would average the
    whole-sequence vector towards zero.
  - Why 0.5 s: a short window taken before most movement develops. The length is an
    engineering choice, not an optimum.
  - **Reliability R** is the mean resultant length of the unit horizontal hip
    directions in the window. R = 1 means a perfectly steady direction; R near 0 means
    the dancer is turning.
  - If R < 0.9, the fallback in §3 applies. A turn at the very start is therefore
    detected rather than producing an arbitrary rotation.
- **Scale** = the sequence median of torso length (shoulder midpoint to hip midpoint).
  Coordinates are divided by it, which removes dancer body size.
- **Travel.** Root position minus the first-frame root position, rotated and scaled the
  same way, is appended. Travelling moves therefore keep their path.
- This gives **54 features per frame** (17 × 3 + 3), called the **canonical
  coordinates**. The steps above use only the sequence itself, so applying them to
  validation and test data uses no statistics from those splits.
- **Standardisation.** Per-feature mean and standard deviation are computed over all
  frames of all **training** sequences at 60 fps, in canonical coordinates. The same 54
  values are applied to every frame of every method's input.
- **Augmentation** (§5) is applied to the canonical coordinates **after**
  canonicalisation and **before** standardisation. Two consequences:
  - Canonicalisation cannot cancel it, because the heading and scale steps have
    already run.
  - Rotating already-standardised features would mix axes that have different scales;
    this order avoids that.

**Time handling, with anti-aliasing.** Reducing the frame rate without smoothing makes
fast moves (hits, jabs) alias. Every reduction therefore averages first.
- **DTW:** 60 → 20 fps by averaging non-overlapping 3-frame blocks; variable length.
  If the timing rule in §5 selects 10 fps, 6-frame blocks are used instead.
- **MLP and CNN:** each sequence is first low-pass filtered, then linearly resampled to
  T frames, with T fixed in §3.
  - **Filter:** a centred moving average (box filter) over w = max(1, round(N / T))
    source frames, applied to each feature separately.
  - **Edges:** padded by reflection, so the output has the same length N as the input.
  - **Known limitation:** a box filter is a simple low-pass with imperfect stop-band.
    The remaining aliasing risk is covered by the spectral check in §3.
  - The MLP flattens the result to T × 54 inputs; the CNN reads 54 channels × T frames.

**What resampling does and does not do.** It normalises the **total duration** of a
sequence. If two performances differ only by a constant tempo factor, contain the same
number of repetitions and start in the same phase, they line up after resampling.
It does **not** correct:
- local timing differences, such as phrasing, pauses or accents;
- a different start offset;
- a different number of repetitions.

These differences remain. The CNN tolerates them partly, through local convolutions and
global average pooling; the MLP does not. DTW is the method that handles local timing
explicitly, by warping.

## 5. Methods

| ID | Method | Learning |
|---|---|---|
| F0 | Random and genre-only floors (analytic) | none |
| B1 | DTW on standardised 54-dim frames (definition below); smaller = more similar | none |
| M1 | MLP in NumPy, backprop written by hand: T·54 → 512 → ReLU → 128 → L2-normalise. He-normal initialisation, float32 training, no normalisation layers | contrastive |
| M2 | Temporal CNN in PyTorch: 3 × [Conv1d k=5, padding 2 → BatchNorm → ReLU] with 64/128/128 channels, max-pool ×2 after blocks 1–2 (receptive field 32 frames), global average pool → Linear 128 → L2-normalise | contrastive |

For M1 and M2, similarity is the cosine (the dot product of the L2-normalised
embeddings).

**DTW definition.**
- **Frame cost:** Euclidean distance between two standardised 54-dim frames.
- **Step weights (symmetric):** a diagonal step costs 2 × frame cost; a horizontal or
  vertical step costs 1 × frame cost. The first cell (1, 1) counts as a diagonal step
  (weight 2).
- **Distance:** minimum total weighted cost ÷ (n + m), where n and m are the two
  sequence lengths. With these weights every warping path has the same total weight,
  n + m. The denominator is therefore the same for every path, and the result is the
  weighted mean cost along the optimal path. Dividing by the raw path length was
  considered and not adopted: that denominator depends on the chosen path.
- **Verification on synthetic data, before any real distance:**
  - Identical sequences give 0.
  - A copy with every frame repeated (time-stretched) gives 0.
  - Two hand-computed 3 × 3 and 3 × 4 cases match exactly.
  - Distance is symmetric: d(a, b) = d(b, a).
- **Implementation:** Numba-compiled, checked against a pure-Python reference on 20
  random training pairs; maximum absolute difference < 1e-9.

**DTW timing rule (training data only).**
- **Workload:**
  - validation: 120 queries against the validation + training gallery = 95,468 pairs;
  - primary test: 343 queries against the test + training gallery = 346,758 pairs. The
    upper bound is 343 × 1,046 = 358,778; removing each query's own dancer lowers it.
  - Total: 442,226 pairs.
  - The secondary gallery and the sensitivity analyses are subsets of the primary test
    distance matrix, so they cost nothing extra.
- **Benchmark:** before any validation or test distance is computed, time 300 random
  cross-dancer training pairs (seed 2026) on the M2 Mac and extrapolate to 442,226
  pairs.
- **Settings ladder.** Use the first setting whose estimate is ≤ 3 hours:
  1. Unconstrained DTW at 20 fps.
  2. Unconstrained DTW at 10 fps.
  3. DTW at 10 fps with a band around the length-scaled diagonal, radius 10% of the
     longer sequence.
- **If all three exceed 3 hours,** B1 is reported as computationally infeasible under
  this protocol. No further setting is invented. The three tests involving B1 are
  dropped from the Holm family, which then has 3 tests (§6).
- The choice depends on timing only, never on accuracy. The measured times and the
  chosen setting are recorded.

**Training (M1 and M2, identical).**
- **Loss:** InfoNCE (NT-Xent). For each of the 32 embeddings in a batch, a softmax with
  temperature τ is taken over the other 31; the loss is the mean cross-entropy of
  picking the pair partner. τ is chosen in Tuning below; 0.1 is used for the gradient
  checks and timing runs.
- **Batch sampler (fixed before training, not chosen by performance).** Draw 4 of the
  10 genres, then 4 of each genre's training choreographies, all without replacement.
  For each choreography, draw 2 of its dancers and 1 variation per dancer, uniformly.
  This gives 4 × 4 × 2 = 32 embeddings. Each sequence's positive is its pair partner.
  - **Why:** of each anchor's 30 negatives, 6 (20%) come from the same genre, against
    about 8.5% under uniform choreography sampling. The model must therefore separate
    choreographies **within** a genre, not just recognise the genre.
  - If QC leaves a genre with fewer than 4 usable training choreographies (each needs
    at least 2 dancers), all of that genre's usable ones are taken.
- **Optimiser:** Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8), L2 weight decay 1e-4,
  cosine learning-rate decay to 0, no warm-up. Adam is written in NumPy for M1.
- **Budget:** 4,000 steps. Validation mAP is evaluated every 100 steps, and the
  checkpoint with the best value is kept (earliest one if tied).
  - mAP is used for selection because, with only 120 validation queries, it changes
    more smoothly than Hit@1. Hit@1 remains the primary test metric.
- **Augmentation** (canonical coordinates, §4): random rotation about the vertical
  axis, uniform in ±a, with a measured on training data (§3, item 8).
  - There is **no scale augmentation**. Each sequence is already divided by its own
    torso length, so a random rescale would only imitate an error that this
    normalisation removes.
  - **Unit test:** a rotated copy of a training sequence must give a different model
    input after the full pipeline, while a 0° rotation must give an identical one. This
    shows the augmentation reaches the model.
- **Seeds** control initialisation, batch sampling and augmentation. The device (CPU or
  MPS) is recorded, and possible MPS non-determinism is stated.
- **M1 gradient checks before training** (float64, random biases to avoid ReLU kinks,
  relative error < 1e-5):
  - the **full loss** (InfoNCE ∘ L2-normalisation ∘ MLP) with respect to every
    parameter;
  - the InfoNCE gradient with respect to the embeddings, checked on its own;
  - the L2-normalisation gradient, checked on its own.
- **Timing check on M2 Mac before full runs:** training data only.

**Tuning (validation only, separately for M1 and M2).**
- **Grid:** learning rate ∈ {3e-4, 1e-3, 3e-3} × temperature τ ∈ {0.05, 0.1, 0.2},
  with seed 0 and 4,000 steps. That is 9 runs per model.
  - The pair with the best validation mAP is chosen. Ties go to the smaller learning
    rate, then to τ = 0.1.
  - Why τ is tuned: τ controls how hard the loss pushes on the most similar negatives,
    so it can change what the encoder learns (Wang & Liu, CVPR 2021). Common values lie
    between 0.05 and 0.5, and SupCon (Khosla et al., 2020) uses 0.1.
  - The grid is joint, because the best learning rate can depend on τ.
  - Compute is small: 9 runs per model on networks of under 8M parameters.
- **Budget check.** If the chosen run's best checkpoint falls in the last 10% of steps,
  the chosen learning rate is re-run once with 8,000 steps (seed 0). The final budget is
  then 8,000, wherever that run peaks.
- Architecture, sampler, batch size, weight decay and augmentation are not tuned. No
  search beyond this grid is opened after validation results are seen.
- Final: seeds 0–4 with the chosen settings.

## 6. Evaluation

**Definitions.**
- **Gallery rule.** For every query q, all sequences of q's own dancer are removed from
  the gallery, q itself included.
- **Positives.** The positives P(q) are the remaining gallery items with the same
  (genre, code).
- **Ties.** Ties in a ranking are broken by sequence name, so results are deterministic.

**Primary gallery = held-out split + training sequences.**
- Validation (used for model selection) has one choreography per genre. A validation-only
  gallery would give the genre-only shortcut Hit@1 = 1.0, so training sequences must be
  added there.
- Test then uses the **same construction**: test plus training sequences. With
  validation + training for selection but test-only for the final number, the model
  would be chosen against 6 same-genre distractor choreographies and judged against 2,
  which is a different task.
- The training sequences in the gallery are known choreographies. Confusing a new
  choreography with a known one is exactly the realistic error the task must measure.
- The test-only gallery is kept as secondary, for comparison with the feasibility
  floors.

| Queries | Gallery | Role | Queries / pairs | Random Hit@1 | Genre-only Hit@1 |
|---|---|---|---|---|---|
| validation | val + train | model selection | 120 / 95,468 | 0.0101 | 0.146 |
| test | **test + train** | **primary** | 343 / 346,758 | 0.0076 | 0.1094 |
| test | test only | secondary | 343 / 113,682 | 0.0231 | 0.3332 |
| test (−4 shared-name) | test + train | sensitivity | 295 / 284,498 | 0.0079 | 0.1137 |
| test (−4 shared-name) | test only | sensitivity | 295 / 84,018 | 0.0267 | 0.3875 |

**Metrics** (all on the primary gallery unless stated otherwise). Each query has
several positives (other dancers × variations). "Hit" is therefore used, not the
information-retrieval "recall", which would be the fraction of all positives found.
- **Primary: Hit@1** (top-1 retrieval accuracy).
  - hit₁(q) = 1 if the top-ranked gallery item is in P(q), otherwise 0.
  - Hit@1 = mean of hit₁(q) over the test queries.
- **Secondary:**
  - **Hit@5:** hit₅(q) = 1 if any of the top 5 items is in P(q); Hit@5 is its mean
    over queries.
  - **mAP:** AP(q) = (1/|P(q)|) × Σ over ranks k holding a positive of precision@k;
    mAP is the mean of AP(q) over queries.
  - **ROC-AUC** over all (query, gallery item) pairs, positive = item in P(q). It is
    also computed within genre, using only same-genre gallery items. The DTW score is
    −distance.
  - Per-genre Hit@1 (descriptive).
- **Seeds.**
  - hit₁, hit₅ and AP are averaged over seeds **per query**, then bootstrapped as in
    Statistics.
  - AUC is computed per seed and reported as mean ± SD across seeds, with no CI.
- **Validation scores** of every tuning and final run are reported, labelled
  "validation (used for selection)". They are not results.

**Sensitivity analyses** (reported in addition to the primary results, never replacing
them):
- Repeat the analysis without the 4 shared-name test choreographies, removed both as
  queries and from the gallery. Training sequences stay in the gallery.
- **Same-name confusion.** For the queries of those 4 choreographies, count how often
  the top-1 result is a choreography of another genre with the **same name**. Such
  matches can be in test or in training (gLH_ch02 paddbre, gLH_ch01 slide, gPO_ch08 and
  gWA_ch04 walk).

**Statistics.**
1. **Per-query scores.**
   - Learned models: hit₁(q) averaged over seeds 0–4. Seed-level mean ± SD of Hit@1 is
     reported as well. No seed is ever selected on test.
   - DTW: deterministic, one run.
   - **Genre-only floor:** each query's **expected** hit₁, i.e. |P(q)| ÷ (number of
     same-genre gallery items for q). In a floor comparison the per-query difference is
     model score(q) − floor(q), so the floor varies by query. It is never a single
     constant subtracted from everything.
2. **Fixed gallery.** Rankings and per-query scores are computed **once**, on the full
   gallery. The bootstrap resamples queries only; the gallery is never resampled.
3. **Cluster resampling.**
   - Clusters are the 30 test choreographies.
   - Each resample draws 30 choreographies with replacement, **unstratified**. A drawn
     choreography contributes all of its queries, once per draw.
   - The statistic is the mean per-query score over the resampled queries.
   - B = 10,000, `numpy.random.default_rng(2026)`.
   - **Why not stratified by genre?** Stratification would match the design (3 test
     choreographies per genre). But with only 3 clusters per stratum, the bootstrap
     variance of each stratum's mean is shrunk by the factor (n_h − 1)/n_h = 2/3. CIs
     would be too narrow and p-values too small. Unstratified resampling has factor
     29/30, and the variation it adds in genre composition makes it, if anything,
     conservative. It is therefore kept.
4. **Paired differences.** For a comparison A − B, the same resampled clusters are used
   for both, and Δ* = mean_A* − mean_B* is computed on each resample. The observed
   difference is Δ̂.
5. **95% CI:** the 2.5th and 97.5th percentiles of Δ*.
6. **Two-sided p-value.** Resampling is centred on the null:

   p = (1 + #{ |Δ* − Δ̂| ≥ |Δ̂| }) / (B + 1)

   The +1 keeps p > 0 and gives a valid Monte Carlo p-value.
7. **What the CIs cover.**
   - Bootstrap CIs and p-values describe uncertainty over **which choreographies were
     held out**. They are conditional on the trained models (seed-averaged) and the
     fixed gallery.
   - Training randomness is described **separately**, by the seed-level SD.
   - The bootstrap does not combine the two.
8. **Holm family (α = 0.05, 6 tests).**
   - M1 − B1, M2 − B1 and M2 − M1 in Hit@1.
   - M1 − floor, M2 − floor and B1 − floor, using per-query floors (item 1).

   Holm-adjusted p-values are reported. Secondary metrics get CIs only, no tests. If B1
   is infeasible (§5), the family is M2 − M1, M1 − floor and M2 − floor.
9. **Limitations, stated in the report:**
   - With only 30 clusters, percentile intervals may be somewhat too narrow.
   - Choreography clusters do not capture dependence through the 3 shared dancers in
     each genre.
   - Validation is small: 10 choreographies and 120 queries. Model selection is
     therefore noisy, and validation scores are optimistic because they were used for
     selection.
   - RQ2 compares two specific architectures, not "time modelling" in isolation (§1).
   - **Shortcuts.** The genre, name and tempo checks do not rule out every shortcut.
     Recording duration, overall motion intensity and recurring rhythmic patterns could
     also carry class information. This is reported as a limitation, not a claim of
     shortcut-free evaluation.

## 7. Process rules

1. **Order of work:**
   - QC
   - DTW synthetic tests, then timing on training data
   - DTW on validation
   - MLP gradient checks, then MLP
   - CNN
   - validation tuning, then the budget check
   - 5 final seeds
   - freeze the final config (git commit)
   - **one** test run
   - analysis, then the demo
2. Test motion data is touched only by QC (§3) before the final config is committed.
   The test evaluation runs once. Every result is reported, including negative ones.
3. Every run is logged with config, seed and git commit.
4. Package versions are pinned in `requirements.txt`, and the Python version is
   recorded.
5. The v1 freeze is a git commit that contains this file with the four SHA-256 values
   filled in, the split file and `requirements.txt`. Its commit hash is recorded in the
   README.
6. The final config holds: QC results, the vertical axis, T, the DTW setting, the chosen
   learning rates and budgets, and the code commit.
7. Any change to this protocol after v1 goes into the deviation log.
8. **Additional experiments.** Beyond the experiments fixed here, a new experiment is
   allowed only under all of these conditions:
   - It tests a stated hypothesis.
   - The hypothesis, the single change, the comparison and the number of seeds are
     written in `EXPERIMENTS.md` **before** the experiment is run.
   - It uses validation data only and is labelled **exploratory**.
   - It cannot change the final configuration used for the test run unless the change
     is entered in the deviation log, with its reason, before that run.
9. **Environment.** Development happens in VS Code on the M2 Mac; Google Colab may be
   used for training.
   - The device of every run is logged.
   - The DTW timing benchmark (§5) is measured on the machine that will compute the DTW
     distances.
10. **Out of scope for v1:** single-camera transfer to the author's own recordings. If
    it is done, it gets its own protocol written before any of those recordings are
    used.

## Changes before freezing

**v0 → v0.1** (review of 15 Nov 2026)
1. Primary test gallery → test + train, to match validation (§6).
2. Resampling wording: it normalises total duration, not local timing (§4).
3. DTW: train-only timing benchmark, a fixed settings ladder and a correctness test
   (§5).
4. Bootstrap fully specified (§6).
5. QC edge cases; axis and unit rules (§3).
6. Heading taken from the first 0.5 s, because of turning moves (§4).

**v0.1 → v0.2** (full pass, 15 Nov 2026)
1. T set from training durations (≥ 10 fps for the median sequence), with anti-alias
   smoothing; DTW uses block averaging (§3, §4).
2. Augmentation applied before standardisation (§4).
3. After-QC rules: split unchanged, queries without positives dropped, feasibility
   re-checked with the same thresholds and rule (§3).
4. Same-name confusion counts training-gallery matches too (§6).
5. Decision rule for "beats" (§1); unambiguous budget check (§5); no silent fallback
   from `keypoints3d_optim` (§2).
6. Limitations added: RQ2 capacity, small validation set. Other clarifications.

**v0.2 → v0.3** (second review, 15 Nov 2026)
1. **Metric renamed** from Recall@1 to **Hit@1**, with formulas for Hit@1, Hit@5, AP
   and positives (§6). The values are unchanged: the feasibility floors were already
   hit-based (§2).
2. **Batch sampler:** 4 genres × 4 choreographies × 2 dancers, giving 20%
   same-genre negatives instead of about 8.5%. Fixed on design grounds before training
   (§5).
3. **RQ2 reworded** as a comparison of two specific architectures: a position-specific
   MLP and a shift-invariant CNN (receptive field 32 frames). Global average pooling is
   kept, with the reason given (§1).
4. **DTW:** symmetric step weights, so the n + m denominator is path-independent;
   synthetic verification tests; workload breakdown with its upper bound; an
   all-settings-infeasible outcome (§5).
5. **Statistics:**
   - per-query genre-only expectations made explicit;
   - CI scope stated: conditional on the models, with seeds reported separately;
   - Holm family defined for the case where DTW is infeasible.

   The recommendation to **stratify** the bootstrap by genre was **not adopted**. With
   3 clusters per genre it would shrink variance by a factor of 2/3 and make the CIs
   too narrow (§6, item 3).
6. **Gradient checks** cover the full loss, InfoNCE and L2-normalisation, not only the
   linear layers (§5).
7. mAP-for-selection rationale stated; no new searches after seeing validation (§5).
8. Shortcut limitation added (§6). Freeze contents defined (§7).

**v0.3 → v0.4** (review of the T rule, 15 Nov 2026)
1. T rule extended with a training-only **spectral check**: motion energy above Nyquist
   must be ≤ 5% for the median sequence, otherwise T is raised in steps of 32 up to 256.
   The full duration distribution and effective frames per second are reported (§3).
2. **Anti-aliasing filter** fully specified: box width, reflect padding, stated
   limitation (§4).
3. **Computational limit** T ≤ 256 stated, with the resulting MLP size (§3).

**v0.4 → v0.5** (design-choice audit, 15 Nov 2026; Appendix A)
1. **τ moved into the validation grid:** {0.05, 0.1, 0.2} × the three learning rates,
   9 runs per model (§5).
2. **Scale augmentation removed.** It is redundant with per-sequence torso
   normalisation. The rotation range is now **measured** on training data (heading noise
   between the first two 0.5 s windows) instead of fixed at 15°. A unit test checks that
   augmentation reaches the model input (§3, §5).
3. **Heading reliability:** the mean resultant length R ≥ 0.9 replaces the 0.25 ×
   hip-width rule. A start in mid-turn is detected and falls back to the world frame
   (§3, §4).
4. **T rule:** the 10 fps starting value is dropped. T is now the smallest candidate in
   64–256 that keeps 95% of motion energy for the median training sequence. The same
   energy share is reported for the two DTW rates (§3).
5. **Adam settings and warm-up** stated explicitly (§5).

**v0.5 → v0.6** (working agreement, 15 Nov 2026)
1. Rule for additional, hypothesis-driven experiments (§7.8).
2. Environment: VS Code locally, Colab optional for training, device logged (§7.9).
3. Own-video transfer stated as out of scope for v1 (§7.10).

None of these changes alters the split, the feasibility thresholds or any test-based
decision.

## Appendix A — Design-choice audit (v0.5)

Every numerical constant and important method choice is listed below.
- **Source** says where the choice comes from:
  - **Lit** — literature or standard practice
  - **Train** — measured on training data only
  - **Val** — bounded validation selection
  - **Compute** — fixed by the M2 Mac's capacity
  - **Design** — a stated engineering choice, not claimed to be optimal
- **Impact** says whether the choice could change a conclusion: H high, M medium,
  L low.
- **Action** says whether v0.5 changed it.

| # | Choice | Value / rule | Source | Justification | Impact | Action |
|---|---|---|---|---|---|---|
| 1 | Split | 6/1/3 choreographies per genre, seed 2026 | Design | Pre-registered in the feasibility check | H | none (frozen) |
| 2 | Annotation | `keypoints3d_optim` | Lit | Smoothed version documented by AIST++ | L | none |
| 3 | QC minimum length | 2 s | Design | Safety net; AIST++ motions are 7.4–48 s | L | none |
| 4 | QC trim / gap / missing limits | 10% / 0.5 s / 10% | Design | Gaps longer than about one beat cannot be interpolated faithfully | L (no exclusions expected; counts reported) | none |
| 5 | Scale outlier band | 0.5–2× training median | Design | Catches unit or reconstruction failures, not body-size differences | L | none |
| 6 | Vertical-axis threshold | 90% of norm | Design | Refuses to guess when the axis is ambiguous | L | none |
| 7 | Heading window | first 0.5 s | Design | Short and early; turns are caught by the R check | M | reliability rule added |
| 8 | Heading reliability | R ≥ 0.9, else world frame | Design + Train | R is the standard circular statistic. The R distribution and the world-frame heading distribution are reported | M | **new** |
| 9 | Scale normalisation | median torso length | Design | Torso length barely changes when the body bends; the median resists outliers | M | none |
| 10 | Features | 17 × 3 root-relative + 3 travel | Design | Pose plus path; nothing else added | M | none |
| 11 | Standardisation | per feature, training frames | Lit | Standard; no leakage | L | none |
| 12 | Resampling length T | smallest of 64–256 keeping 95% of the median sequence's motion energy | Train + Compute | Spectral measurement on training only; 95% energy bandwidth convention; 256 is the compute cap | M | **changed** (10 fps start dropped) |
| 13 | Anti-alias filter | box, width N/T, reflect padding | Design | Simplest low-pass; remaining risk covered by #12 | L | none |
| 14 | DTW frame rate | 20 fps, else 10 fps | Compute + Train | Set by the timing ladder; energy share at 10 Hz and 5 Hz reported | M | energy share reported |
| 15 | DTW step weights / normalisation | symmetric, ÷ (n + m) | Lit | Sakoe & Chiba (1978) symmetric form; path-independent denominator | M | none |
| 16 | DTW constraint | none; 10% band only if forced by timing | Compute | Unconstrained is the reference; the band exists only for compute | M | none |
| 17 | DTW runtime limit | 3 h | Compute | Fits one session on the Mac | L | none |
| 18 | MLP | T·54 → 512 → 128 | Design | One hidden layer is the simplest backprop-by-hand model; 512 units is mid-size for about 700 sequences | M | none; not tuned |
| 19 | CNN | 3 blocks, k = 5, 64/128/128, receptive field 32, GAP | Design | Small, standard 1D-CNN; GAP rationale in §1 | M | none; not tuned |
| 20 | Embedding dimension | 128 | Lit | Common in contrastive retrieval; far above 100 classes | L | none |
| 21 | Loss | InfoNCE | Lit | Oord et al. 2018; Chen et al. 2020 | H | none |
| 22 | Temperature τ | {0.05, 0.1, 0.2} by validation | Val + Lit | Changes hardness weighting (Wang & Liu 2021) | H | **now tuned** |
| 23 | Batch | 4 genres × 4 choreographies × 2 = 32 | Design | Forces 20% same-genre negatives; a larger batch would dilute this share | H | none (set in v0.3) |
| 24 | Optimiser | Adam 0.9 / 0.999 / 1e-8 | Lit | Kingma & Ba defaults | L | stated |
| 25 | Learning rate | {3e-4, 1e-3, 3e-3} by validation | Val + Lit | Brackets the Adam default 1e-3 | H | none |
| 26 | Weight decay | 1e-4 | Lit | Common default; early stopping is the main regulariser | L | none |
| 27 | Schedule | cosine to 0, no warm-up | Lit | Standard; no warm-up needed for a small model with Adam | L | stated |
| 28 | Budget | 4,000 steps, once ×2 if peak in last 10% | Design + Val | Each training choreography is seen about 1,000 times; budget check on validation curves | M | none |
| 29 | Validation interval | every 100 steps | Compute | 40 checkpoints; evaluation is cheap | L | none |
| 30 | Selection metric | validation mAP | Design | Smoother than Hit@1 with 120 queries | M | none |
| 31 | Rotation augmentation | ±a, measured heading noise, ≤ 30° | Train | Imitates real residual heading error | M | **changed** (was ±15°) |
| 32 | Scale augmentation | none | Design | Redundant with per-sequence normalisation | L | **removed** |
| 33 | Seeds | 5 (0–4) | Compute | Enough for a seed SD; total cost stays small | M | none |
| 34 | Primary metric | Hit@1, test + train gallery | Design | Matches the selection setting | H | none |
| 35 | Bootstrap | 30 clusters, unstratified, B = 10,000 | Lit | Efron & Tibshirani; Monte Carlo SE of p ≈ 0.002 at p = 0.05 | M | none |
| 36 | Test level | α = 0.05, Holm, 6 tests | Lit | Holm (1979) | M | none |
| 37 | CI level | 95% percentile | Lit | Standard | L | none |
| 38 | Gradient-check tolerance | 1e-5 relative, float64 | Lit | Standard for float64 finite differences | L | none |

**Unresolved decisions:** none. Every row is either fixed with its stated basis or set
by a rule that runs on training or validation data before the test run.

## Amendment A1 — 7-fold group cross-validation (protocol-v2)

Adopted 15 Nov 2026, **before any learned model (M1, M2) was trained**. The test set
(30 choreographies) and the test lock are unchanged. The v1 text above is kept as written;
where it conflicts with this amendment, this amendment applies.

**Why.** Model selection on 10 validation choreographies is noisy (§6, limitations).
Cross-validation over all 70 development choreographies uses 7 times as many held-out
choreographies for every selection.

**Folds** (`splits/cv_folds.json`, generated by `src/make_folds.py`, seed 2026,
SHA-256 `b68f45722e30e54bda95e5f19c4ee33ae1281796f87bf77b485243d046f5b664`)
- Development = original train + validation choreographies: 7 per genre, 70 in total.
- 7 folds, each with exactly one choreography per genre (10 per fold).
- Fold 0 is the original validation set. Folds 1–6 take the 6 original training
  choreographies of each genre in a seeded random order.
- In fold f: training = the other 6 folds (60 choreographies); validation = fold f.
- The validation gallery is all 70 development choreographies minus the query's
  dancer, the same construction as v1. Floors per fold: random 0.0097–0.0101,
  genre-only 0.140–0.146.

**Statistics learned inside a fold** (feature standardisation) use only that fold's
training sequences.

**Pre-fixed design constants.** T = 96, the vertical axis and the rotation range (30°)
were measured on the original 60 training choreographies before CV was adopted. They
are kept unchanged for all folds.
- In fold 0 they are fully independent of the validation data.
- In folds 1–6 the validation choreographies contributed to them.
- This is reported as a limitation; its size is not claimed to be negligible.

**Selection procedure (M1 and M2 separately).**
1. **Grid:** learning rate {3e-4, 1e-3, 3e-3} × τ {0.05, 0.1, 0.2}, seed 0, 4,000
   steps, all 7 folds (63 runs). Each run keeps its best-validation-mAP checkpoint. A
   configuration's score is its mean validation mAP over the 7 folds.
2. **Seed confirmation:** the 2 best configurations are re-run with seeds 1 and 2 on
   all 7 folds. The winner is the one with the higher mean over 3 seeds × 7 folds. Ties
   go to the smaller learning rate, then τ = 0.1.
3. **Budget check:** if, for the winner at seed 0, the best checkpoint falls in the last
   10% of steps in 4 or more of the 7 folds, the winner is re-run on all folds with
   8,000 steps (seed 0). Its step counts then feed item 5.
4. **E1, rotation augmentation**, at the winning learning rate and τ: a ∈ {0°, 15°, 30°},
   seed 0, all 7 folds.
   - Compare **paired** per-fold differences d_f = mAP(a, f) − mAP(0°, f).
   - A non-zero a is adopted only if mean(d) > 0 **and** mean(d) > 2 × SD(d)/√7.
   - If both 15° and 30° qualify, take the larger mean(d). Otherwise take 0°.
5. **Final models:** trained on all 70 development choreographies with the chosen
   settings; standardisation refitted on all 70.
   - Number of steps = median over the winner's runs (all folds and seeds) of the
     best-checkpoint step, rounded to the nearest 100.
   - Seeds 0–4. No checkpoint selection, since no validation data remains.

Validation results are reported as mean ± SD over folds, labelled "validation (used for
selection)".

**Test evaluation (replaces the primary gallery in §6).** The primary gallery is the
test sequences + the sequences of all 70 development choreographies, minus the query's
dancer. Floors (pre-QC = post-QC, 0 exclusions): random Hit@1 0.0068, genre-only
0.0982. The test-only secondary gallery and all statistics in §6 are unchanged; the
sensitivity floors are recomputed.

**DTW window (E2c; added 16 Nov 2026, before any windowed DTW result and before any
learned model was trained).** v1 used unconstrained DTW and tuned nothing, while M1 and M2
get a tuning grid. In the DTW literature the warping window w is the main setting and is
chosen by cross-validation on training data (UCR archive method). B1 now gets the same
treatment. This replaces the settings ladder of §5 and Appendix A row 16 for B1.
- Grid: w ∈ {5%, 10%, 20% of the longer sequence, unconstrained}, 20 fps (O5).
- The band is centred on the length-scaled diagonal j = i·(m − 1)/(n − 1), i.e. on
  normalised time. A length difference alone therefore never excludes the end cell.
  A valid path for the narrowest window is unit-tested for all length pairs 60–300
  frames (real sequences: about 127–240) and checked again for every pair at run time;
  any missing path stops the run.
- In every fold, the standardisation is refitted on that fold's training sequences only.
- Selection: highest mean validation mAP over the 7 folds; on a tie, the smaller window.
- Check: fold 0, unconstrained, reproduces the v1 validation result (E2).
- Reported: the CV result of all four windows, including unconstrained.

**Test evaluation of DTW.** B1 uses the chosen window, with standardisation fitted on all
70 development choreographies (the same data as the final learned models). If the chosen
window is not "unconstrained", unconstrained DTW is also reported on test as a descriptive
row, outside the Holm family, to show whether tuning the window helped.

**Implementation parity between M1 and M2.** One training loop for both (sampler,
learning-rate schedule, validation every 100 steps, checkpointing); only the model
differs. Weight decay is L2 on weight matrices and convolution kernels only, not on
biases or BatchNorm parameters, as in M1 (PyTorch parameter groups).

**Compute.** The estimate is 6–8 hours in total. It is checked against the first
measured runs and updated in `EXPERIMENTS.md`.

## Deviation log

| Date | Section | Change | Reason | Before or after seeing results? |
|---|---|---|---|---|
| 2026-11-15 | §4 anti-alias filter | Box width w = round(N / T) is raised to the next odd number when even | §4 requires a **centred** moving average; an even width shifts the signal by half a frame. Found by a unit test on a synthetic sine | Before any model run; no validation or test result exists |
| 2026-11-15 | §5 tuning, §6 primary gallery | 7-fold group cross-validation over the 70 development choreographies; seed confirmation of the top 2 configurations; E1 rule changed to paired per-fold differences; final models trained on all 70 development choreographies; test gallery = test + development (Amendment A1) | 10 validation choreographies make selection noisy. Seeds and folds answer different questions, so both are kept. Fold SD mixes choreography difficulty, so E1 uses paired differences | Before any learned model was trained. Only the unconstrained DTW validation result (fold 0, E2) existed |
| 2026-11-16 | §5 B1 settings, Appendix A row 16 | DTW warping window chosen on the 7 folds from {5%, 10%, 20%, unconstrained} by mean mAP (E2c); unconstrained DTW also reported on test as a descriptive row; DTW test standardisation from all 70 development choreographies; M1/M2 implementation parity (Amendment A1) | Fair comparison: M1 and M2 get a tuning grid, so B1 gets its main setting tuned by the literature's standard (cross-validation). An untuned baseline would weaken any claim that M1 or M2 beat it | Before any learned model was trained and before any windowed DTW result. The unconstrained fold 0 result (E2: Hit@1 0.7667, mAP 0.5855) was known |
| 2026-11-16 | A1 item 5 (final models) | Clarification: a final model follows the cosine learning-rate schedule of its selection runs (length = selection budget: 4,000 steps, or 8,000 if extended) and stops after the selected number of steps. Same rule for M1 and M2, each with its own budget and steps | A1 did not say whether the schedule is rescaled to the final step count. The selected checkpoints lie at that point of the selection schedule (M1: step 200 of 4,000, learning rate at 99.4% of its start value; corrected on 17 Nov from a miscalculated 99.8%); rescaling to 200 steps would train along a different, never-validated path | After M1 selection (G1), before any final training. Decided by the principle of reproducing the validated procedure, not by a result |
| 2026-11-18 | §6 sensitivity analyses and secondary gallery, under A1 | Clarifications for the A1 gallery: (1) **Same-name confusion** uses the move names of the official title list `choreo.xlsx` (compared after trimming spaces and ignoring case). The list of possible matches in §6 was written for the v1 gallery (test + training); the A1 gallery also contains the validation choreography gJB_ch04, also named paddbre, so it counts as a same-name match too. For M1 and M2 the count is given per seed and as the mean over seeds. (2) **Tests only on the primary gallery:** the test-only gallery and both sensitivity galleries get the same metrics and comparisons with 95% CIs, but no p-values; the Holm family (§6 item 8) is unchanged. (3) **Sensitivity floors** recomputed for A1 from the sequence names: 0.0070 / 0.1015 (test + development) and 0.0267 / 0.3875 (test only) | A1 changed the gallery but did not restate these items; written down so nothing about the test analysis is decided after seeing it | Before the freeze and before any test score; no test result exists |
