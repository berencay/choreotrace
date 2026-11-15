"""Stage 2c: QC stage B (training only) and stage C (all splits, counts only).

PROTOCOL.md §3 rules 5-10. Output: results/qc_stage_b.json
"""
import json
import pickle
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from src.check_aistpp import NAME
from src.qc import stage_a
from src.representation import (FPS, HEADING_FRAMES, L_ANK, MIN_R, NOSE, R_ANK,
                                canonicalize, heading, torso_length)

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "keypoints3d.zip"
SPLIT = ROOT / "splits" / "choreography_split.json"
IGNORE = ROOT / "data" / "ignore_list.txt"
OUT = ROOT / "results" / "qc_stage_b.json"

T_CANDIDATES = list(range(64, 257, 32))       # rule 7
MAX_SHARE = 0.05                             # rule 7: keep 95% of motion energy
AXIS_SHARE = 0.90                            # rule 5
ROT_CAP_DEG = 30.0                           # rule 8
SCALE_BAND = (0.5, 2.0)                      # rule 10


def load_all():
    """Yield (name, split, music id, clean array) for every sBM sequence passing stage A."""
    split = json.loads(SPLIT.read_text())["assignment"]
    ignored = set(IGNORE.read_text().split())
    with zipfile.ZipFile(ZIP) as z:
        for member in sorted(z.namelist()):
            stem = PurePosixPath(member).stem
            m = NAME.match(stem)
            if (not member.endswith(".pkl") or "__MACOSX" in member or not m
                    or stem in ignored or m.group(2) != "sBM"):
                continue
            with z.open(member) as f:
                x, reason = stage_a(pickle.load(f))   # trusted: official release
            if reason == "ok":
                yield stem, split[f"{m.group(1)}_{m.group(6)}"], m.group(5), x


def energy_share_above(feats, cutoff_hz):
    """Share of velocity power above cutoff_hz, summed over all features."""
    v = np.diff(feats, axis=0)
    power = (np.abs(np.fft.rfft(v, axis=0)) ** 2).sum(axis=1)
    freqs = np.fft.rfftfreq(len(v), d=1 / FPS)
    return float(power[freqs > cutoff_hz].sum() / power.sum())


def pct(values, ps=(0, 10, 50, 90, 100)):
    return {f"p{p}": round(float(np.percentile(values, p)), 4) for p in ps}


def main():
    data = list(load_all())
    train = [(n, mus, x) for n, p, mus, x in data if p == "train"]
    report = {"n_train": len(train)}

    # Rule 5: vertical axis from the mean ankle-to-nose vector over all training frames
    up = np.concatenate([x[:, NOSE] - (x[:, L_ANK] + x[:, R_ANK]) / 2 for _, _, x in train]).mean(axis=0)
    share = np.abs(up) / np.linalg.norm(up)
    up_axis = int(np.argmax(share))
    report["vertical"] = {"mean_ankle_to_nose": up.round(3).tolist(), "share": share.round(4).tolist(),
                          "axis": up_axis, "sign": int(np.sign(up[up_axis]))}
    if share[up_axis] < AXIS_SHARE:
        raise SystemExit(f"STOP: no axis carries {AXIS_SHARE:.0%} of the vertical vector (rule 5).")

    # Rule 6: units
    torsos = np.array([np.median(torso_length(x)) for _, _, x in train])
    train_scale = float(np.median(torsos))
    report["units"] = {"median_torso_length": round(train_scale, 3), "per_sequence": pct(torsos)}

    # Durations and canonical features (training)
    durations = np.array([len(x) / FPS for _, _, x in train])
    feats = [canonicalize(x, up_axis)[0] for _, _, x in train]
    report["durations_s"] = pct(durations)

    # Rule 7: T by the spectral check
    t_table = {}
    for T in T_CANDIDATES:
        shares = [energy_share_above(f, T / (2 * d)) for f, d in zip(feats, durations)]
        t_table[T] = pct(shares, (10, 50, 90))
    chosen = next((T for T in T_CANDIDATES if t_table[T]["p50"] <= MAX_SHARE), T_CANDIDATES[-1])
    report["T"] = {"chosen": chosen, "passed": t_table[chosen]["p50"] <= MAX_SHARE,
                   "energy_share_above_nyquist_by_T": t_table,
                   "effective_fps_at_duration": {k: round(chosen / v, 2) for k, v in pct(durations, (10, 50, 90)).items()}}
    report["dtw_energy_share_above"] = {f"{hz}Hz": pct([energy_share_above(f, hz) for f in feats], (10, 50, 90))
                                        for hz in (10, 5)}

    # Rule 8: heading reliability and rotation range
    r0, init_deg, diffs = [], [], []
    for _, _, x in train:
        a0, ra = heading(x, up_axis, 0)
        a1, rb = heading(x, up_axis, HEADING_FRAMES)
        r0.append(ra)
        init_deg.append(np.degrees(a0))
        if ra >= MIN_R and rb >= MIN_R:
            diffs.append(abs(np.degrees(np.angle(np.exp(1j * (a1 - a0))))))
    a = min(float(np.percentile(diffs, 95)), ROT_CAP_DEG) if diffs else 0.0
    report["heading"] = {"R_first_0.5s": pct(r0), "share_R_below_0.9": round(float(np.mean(np.array(r0) < MIN_R)), 4),
                         "initial_heading_deg_world": pct(init_deg),
                         "n_stable_both_windows": len(diffs),
                         "rotation_range_deg": round(a, 2), "rotation_on": a >= 1.0}

    # Rule 9: duration against music id (descriptive)
    by_music = defaultdict(list)
    for (_, mus, _), d in zip(train, durations):
        by_music[mus[-1]].append(d)
    report["duration_by_music_index"] = {k: round(float(np.median(v)), 2) for k, v in sorted(by_music.items())}

    # Rule 10 (stage C): scale band and heading flag on every split, counts only
    lo, hi = SCALE_BAND[0] * train_scale, SCALE_BAND[1] * train_scale
    stage_c = {p: {"checked": 0, "scale_excluded": 0, "heading_flagged": 0} for p in ("train", "val", "test")}
    excluded = []
    for name, p, _, x in data:
        s = float(np.median(torso_length(x)))
        stage_c[p]["checked"] += 1
        if not np.isfinite(s) or s <= 0 or not lo <= s <= hi:
            stage_c[p]["scale_excluded"] += 1
            excluded.append([name, p])
        elif heading(x, up_axis)[1] < MIN_R:
            stage_c[p]["heading_flagged"] += 1
    report["stage_c"] = stage_c
    report["stage_c_excluded"] = excluded

    OUT.write_text(json.dumps(report, indent=1))
    v, u, h = report["vertical"], report["units"], report["heading"]
    print(f"Training sequences: {len(train)}")
    print(f"Vertical axis: {v['axis']} (sign {v['sign']}), share {v['share']}")
    print(f"Median torso length: {u['median_torso_length']}")
    print(f"Durations (s): {report['durations_s']}")
    print("Median energy share above Nyquist by T:",
          {T: t_table[T]["p50"] for T in T_CANDIDATES})
    print(f"Chosen T = {chosen} (passed: {report['T']['passed']}), "
          f"effective fps at duration p10/p50/p90: {report['T']['effective_fps_at_duration']}")
    print(f"DTW energy share above 10 Hz / 5 Hz (median): "
          f"{report['dtw_energy_share_above']['10Hz']['p50']} / {report['dtw_energy_share_above']['5Hz']['p50']}")
    print(f"Heading R (first 0.5 s): {h['R_first_0.5s']}, share below 0.9: {h['share_R_below_0.9']}")
    print(f"Rotation range a = {h['rotation_range_deg']} deg from {h['n_stable_both_windows']} stable sequences")
    print(f"Median duration by music index: {report['duration_by_music_index']}")
    print(f"Stage C: {stage_c}")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
