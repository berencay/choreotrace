"""Model selection for one learned model (PROTOCOL.md §5 and Amendment A1, items 1-4).

  python -m src.grid select --model mlp
      1. Grid: lr {3e-4, 1e-3, 3e-3} x tau {0.05, 0.1, 0.2}, seed 0, 4,000 steps,
         rotation 30°, all 7 folds (63 runs). Score = mean over folds of the best
         validation mAP of each run.
      2. Seed confirmation: the 2 best configurations, seeds 1 and 2, all folds (28 runs).
         Winner = higher mean over 3 seeds x 7 folds. Ties: smaller lr, then tau = 0.1.
      3. Budget check: if the winner's best checkpoint (seed 0) is in the last 10% of steps
         in 4 or more folds, the winner is re-run with 8,000 steps, seed 0, all folds.
      Final number of steps for item 5 = median best step of the winner's runs (or of the
      8,000-step runs if the budget was extended), rounded to the nearest 100.

  python -m src.grid e1 --model mlp
      4. E1: rotation a in {0°, 15°, 30°} at the winning lr and tau, seed 0, all folds.
         Paired per-fold differences d_f = mAP(a) - mAP(0°); a non-zero a only if
         mean(d) > 0 and mean(d) > 2 SD(d)/sqrt(7); if both qualify, the larger mean(d).

Reproducibility
- Both commands refuse to start if src/ or splits/ have uncommitted changes, so the
  commit SHA stored with every run identifies its exact code.
- Both commands refuse to start unless the model's two sanity checks (memorise, trial)
  passed on exactly the current code and data.
- Every run is saved atomically with its provenance: commit SHA, hash of the source code,
  checksums of the fold file and of qc_stage_b.json, and content hashes of the cached
  training and validation features. A saved run is reused only if its settings and all of
  these match; otherwise the command stops and says what differs. An interrupted command
  can simply be started again.
Decisions follow the rules above only (pure functions below, unit-tested). All
comparisons use full-precision values; four decimals are used only for printing.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import src.train as T

OUT = Path(__file__).resolve().parent.parent / "results"
LRS = (3e-4, 1e-3, 3e-3)
TAUS = (0.05, 0.1, 0.2)
K = 7
ROTATION = 30.0                      # D7; E1 decides the final value
STEPS = 4000


# ---------- decision rules (pure, unit-tested) ----------

def tie_key(cfg):
    """Ordering used for ties: smaller learning rate, then tau = 0.1."""
    lr, tau = cfg
    return (lr, tau != 0.1, tau)


def rank(scores):
    """Configurations from best to worst mean mAP; ties by tie_key."""
    return sorted(scores, key=lambda c: (-scores[c], tie_key(c)))


def budget_check(best_steps_seed0, steps):
    """(folds whose best checkpoint is in the last 10% of steps, extend to 2 x steps?)"""
    late = int((np.asarray(best_steps_seed0) > 0.9 * steps).sum())
    return late, late >= 4


def final_steps(best_steps):
    return int(round(float(np.median(best_steps)) / 100) * 100)


def grid_edge(winner):
    return [name for name, v, grid in (("lr", winner[0], LRS), ("tau", winner[1], TAUS))
            if v in (grid[0], grid[-1])]


def e1_decision(base, by_angle):
    """base: per-fold mAP at 0°; by_angle: {angle: per-fold mAP}. Returns (angle, stats)."""
    stats, qualified = {}, {}
    for a, m in sorted(by_angle.items()):
        d = np.asarray(m) - np.asarray(base)
        mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        ok = mean > 0 and mean > 2 * se
        if ok:
            qualified[a] = mean
        stats[a] = {"mAP_mean": float(np.mean(m)), "diff_mean": mean, "diff_se": se,
                    "folds_better": int((d > 0).sum()), "qualifies": ok}
    return (max(qualified, key=qualified.get) if qualified else 0.0), stats


# ---------- runs ----------

def config(model, fold, lr, tau, rot, seed, steps):
    return {"model": model, "fold": fold, "lr": lr, "tau": tau, "rotation_deg": rot,
            "seed": seed, "steps": steps}


def ensure_runs(model, jobs, steps, prov):
    """jobs: (fold, lr, tau, rotation, seed). Existing files are verified, missing ones run."""
    todo = []
    for j in sorted(jobs):
        path = T.run_path(model, *j, steps)
        if path.exists():
            T.load_run(path, config(model, *j, steps), prov)        # stops on any mismatch
        else:
            todo.append(j)
    print(f"{len(jobs)} runs needed, {len(jobs) - len(todo)} already done (verified), "
          f"{len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    for n, (fold, lr, tau, rot, seed) in enumerate(todo, 1):
        if n == 1 or todo[n - 2][0] != fold:
            data = T.load_fold(fold)
        res, _ = T.run_and_save(data, fold, model, lr, tau, rot, seed, steps, prov,
                                log=lambda *_: None)
        done = (time.perf_counter() - t0) / 60
        print(f"[{n}/{len(todo)}] fold {fold} lr {lr:g} tau {tau:g} rot {rot:g} seed {seed}: "
              f"best mAP {res['best_mAP']:.4f} at step {res['best_step']}   "
              f"({done:.0f} min, about {done / n * (len(todo) - n):.0f} min left)", flush=True)


def get(model, lr, tau, rot, seed, steps, prov, key="best_mAP"):
    """Per-fold values of one configuration, each file verified."""
    out = []
    for f in range(K):
        res = T.load_run(T.run_path(model, f, lr, tau, rot, seed, steps),
                         config(model, f, lr, tau, rot, seed, steps), prov)
        out.append(res["best"]["Hit@1"] if key == "Hit@1" else res[key])
    return np.array(out, dtype=float)


def select(model, steps=STEPS):
    prov = T.provenance()
    T.require_committed(prov)
    T.require_sanity(model, prov)
    print(f"Code {prov['code_sha256'][:12]} (commit {prov['git_commit'][:12]}), "
          f"folds {prov['folds_sha256'][:12]}")
    configs = [(lr, tau) for lr in LRS for tau in TAUS]
    ensure_runs(model, [(f, lr, tau, ROTATION, 0) for lr, tau in configs for f in range(K)],
                steps, prov)
    screen = {}
    for c in configs:
        m = get(model, *c, ROTATION, 0, steps, prov)
        screen[c] = {"mAP_mean": float(m.mean()), "mAP_sd": float(m.std(ddof=1)),
                     "Hit@1_mean": float(get(model, *c, ROTATION, 0, steps, prov, "Hit@1").mean()),
                     "best_step_median": float(np.median(get(model, *c, ROTATION, 0, steps, prov,
                                                             "best_step")))}
    ranked = rank({c: screen[c]["mAP_mean"] for c in configs})
    top2 = ranked[:2]
    print("\nGrid (seed 0, mean ± SD over 7 folds of the best validation mAP)")
    for c in ranked:
        s = screen[c]
        print(f"  lr {c[0]:<7g} tau {c[1]:<5g}  mAP {s['mAP_mean']:.4f} ± {s['mAP_sd']:.4f}   "
              f"Hit@1 {s['Hit@1_mean']:.4f}   median best step {s['best_step_median']:.0f}"
              + ("   <- top 2" if c in top2 else ""))

    ensure_runs(model, [(f, lr, tau, ROTATION, s) for lr, tau in top2 for s in (1, 2)
                        for f in range(K)], steps, prov)
    confirm = {c: float(np.concatenate([get(model, *c, ROTATION, s, steps, prov)
                                        for s in (0, 1, 2)]).mean()) for c in top2}
    winner = rank(confirm)[0]
    print("\nSeed confirmation (mean over 3 seeds x 7 folds)")
    for c in top2:
        print(f"  lr {c[0]:g} tau {c[1]:g}: mAP {confirm[c]:.4f}" + ("   <- winner" if c == winner else ""))

    late, extended = budget_check(get(model, *winner, ROTATION, 0, steps, prov, "best_step"), steps)
    print(f"\nBudget check: best checkpoint in the last 10% of steps in {late}/7 folds"
          + (f" -> re-run with {2 * steps:,} steps" if extended else " -> budget kept"))
    if extended:
        ensure_runs(model, [(f, *winner, ROTATION, 0) for f in range(K)], 2 * steps, prov)
        best_steps = get(model, *winner, ROTATION, 0, 2 * steps, prov, "best_step")
    else:
        best_steps = np.concatenate([get(model, *winner, ROTATION, s, steps, prov, "best_step")
                                     for s in (0, 1, 2)])
    n_final, edge = final_steps(best_steps), grid_edge(winner)
    out = {"model": model, "label": "validation (used for selection)", "provenance": prov,
           "grid": {f"lr={c[0]:g},tau={c[1]:g}": screen[c] for c in ranked},
           "top2": [f"lr={c[0]:g},tau={c[1]:g}" for c in top2],
           "confirmation_mAP_mean_3seeds_7folds": {f"lr={c[0]:g},tau={c[1]:g}": confirm[c] for c in top2},
           "winner": {"lr": winner[0], "tau": winner[1]}, "steps": steps,
           "budget_check": {"folds_in_last_10pct": late, "extended_to_8000": extended},
           "final_steps": n_final, "winner_on_grid_edge": edge}
    path = OUT / f"selection_{model}.json"
    T.atomic_write_json(path, out)
    print(f"\nWinner: lr {winner[0]:g}, tau {winner[1]:g}; final training steps {n_final}"
          + (f"; note: on the grid edge for {', '.join(edge)}" if edge else ""))
    print(f"Saved {path}")
    return out


def e1(model):
    prov = T.provenance()
    T.require_committed(prov)
    T.require_sanity(model, prov)
    sel = json.loads((OUT / f"selection_{model}.json").read_text())
    lr, tau = sel["winner"]["lr"], sel["winner"]["tau"]
    steps = 2 * sel["steps"] if sel["budget_check"]["extended_to_8000"] else sel["steps"]
    angles = (0.0, 15.0, 30.0)
    ensure_runs(model, [(f, lr, tau, a, 0) for a in angles for f in range(K)], steps, prov)
    base = get(model, lr, tau, 0.0, 0, steps, prov)
    chosen, stats = e1_decision(base, {a: get(model, lr, tau, a, 0, steps, prov) for a in angles[1:]})
    print(f"\nE1 at lr {lr:g}, tau {tau:g}, seed 0, {steps} steps")
    print(f"  0°: mAP {base.mean():.4f} ± {base.std(ddof=1):.4f}")
    for a, s in stats.items():
        print(f"  {a:g}°: mAP {s['mAP_mean']:.4f}   paired difference vs 0°: {s['diff_mean']:+.4f} "
              f"(SE {s['diff_se']:.4f}, better in {s['folds_better']}/7 folds) -> "
              + ("qualifies" if s["qualifies"] else "does not qualify"))
    out = {"model": model, "lr": lr, "tau": tau, "steps": steps, "provenance": prov,
           "mAP_mean_0deg": float(base.mean()),
           "angles": {f"{a:g}": s for a, s in stats.items()}, "chosen_rotation_deg": chosen}
    path = OUT / f"e1_{model}.json"
    T.atomic_write_json(path, out)
    print(f"Chosen rotation range: ±{chosen:g}°\nSaved {path}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("select", "e1"))
    ap.add_argument("--model", default="mlp", choices=T.MODEL_NAMES)
    args = ap.parse_args()
    select(args.model) if args.stage == "select" else e1(args.model)


if __name__ == "__main__":
    main()
