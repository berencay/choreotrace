# DanceMatch — experiment and decision log

One entry per decision or experiment, newest at the bottom. An experiment entry is
written **before** the run (hypothesis, single change, comparison, seeds) and completed
after it (result, conclusion). Results are copied from real outputs only.

| # | Date | Type | What | Based on | Result / decision |
|---|---|---|---|---|---|
| D1 | 2026-11-14 | decision | Feasibility run 1 declared invalid | Input was the partial official motions.zip (411 of 1,408) | No decision taken; thresholds unchanged |
| D2 | 2026-11-14 | decision | Data source = keypoints3d.zip | File list = official splits/all.txt (1,408) | Binding feasibility run: all numeric criteria PASS |
| D3 | 2026-11-15 | decision | Criterion 4 PASS | choreo.xlsx (one shared list per genre) + visual check of 5 training groups | DanceMatch confirmed |
| D4 | 2026-11-15 | decision | PROTOCOL.md v0 → v0.6 | Two external reviews + full pass + design-choice audit (Appendix A) | Awaiting freeze as v1 |
| D5 | 2026-11-15 | decision | PROTOCOL.md frozen as v1 (git tag `protocol-v1`) | Hashes recorded in SHA256SUMS; 3 of 4 reproduced from independent copies | Protocol binding from here; changes → deviation log |
| O1 | 2026-11-15 | observation | First look at one training file (gBR_sBM_cAll_d04_mBR0_ch02), `src/inspect_one.py` | Real output on Beren's Mac | dict with `keypoints3d` and `keypoints3d_optim`, both (720, 17, 3) float64 as documented; 0 invalid joint-frames; torso 49.98 and hip width 21.8 → centimetres; y carries 99.8% of the ankle-to-nose vector (one file only); floor is not at y = 0 (min y ≈ 72), irrelevant after root-centring; 12.00 s; optim differs from raw by 0.35 cm on average |
| O2 | 2026-11-15 | observation | QC stage A (`src/qc.py`, rules 1–4) on all sBM sequences | Real output on Beren's Mac; rules unit-tested on 8 synthetic cases first | 703 / 120 / 343 checked, 0 excluded in every split → feasibility results unchanged; `results/qc_stage_a.json` |
