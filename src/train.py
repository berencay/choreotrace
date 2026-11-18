"""Training loop shared by the learned models (PROTOCOL.md §5 and Amendment A1).

One run = one model, one fold, one setting (learning rate, tau, rotation range, seed, steps).

Data of fold f
- training = choreographies of the other 6 folds; validation = fold f;
  gallery = all 70 development choreographies (evaluate() drops the query's own dancer).
- Standardisation: fitted on the fold's training sequences only (6 decimals, as everywhere).
- Model input: canonical -> rotate (training only) -> standardise -> resample to T frames.
  Computed as: resample once per sequence, then rotate and standardise each step.
  Resampling is a weighted average over time whose weights sum to 1, while rotation and
  standardisation act on each frame separately, so the order gives the same numbers
  (unit-tested). It makes every step much cheaper.

Batch (fixed in the protocol): 4 genres x 4 training choreographies x 2 dancers,
1 variation per dancer, rows ordered in pairs. Loss InfoNCE; Adam with L2 weight decay
1e-4; cosine decay of the learning rate to 0, no warm-up. Validation mAP every 100 steps;
the best checkpoint is kept (the earliest on a tie). One seed drives three independent
random streams: initialisation, batch sampling and augmentation.

Commands
  python -m src.train memorise   sanity check: memorise one real training batch
  python -m src.train trial      sanity check: 500 steps on fold 0, training data only
  python -m src.train run ...    a real run (used by the grid later)
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
import time
from math import cos, pi
from pathlib import Path

import numpy as np

from src.evaluate import evaluate
from src.mlp_numpy import Adam, backward, dead_relu_share, forward, infonce, init_params
from src.pipeline import (fit_standardisation_6dp, load_split, qc_settings, resample,
                          rotate_features, standardise)

ROOT = Path(__file__).resolve().parent.parent
FOLDS = ROOT / "splits" / "cv_folds.json"
RUNS = ROOT / "results" / "runs"
WEIGHT_DECAY = 1e-4
EVAL_EVERY = 100
CONFIG_KEYS = ("model", "fold", "lr", "tau", "rotation_deg", "seed", "steps")
VERSION_KEYS = ("code_sha256", "folds_sha256", "qc_stage_b_sha256", "data_train_sha256",
                "data_val_sha256")
QC_B = ROOT / "results" / "qc_stage_b.json"
SANITY_DIR = ROOT / "results"
SANITY_CHECKS = ("memorise", "trial")
CACHE = ROOT / "data" / "cache"
# Files that train the final models and compute their embeddings (D20): every src module that
# `src.final` and `src.cnn` import (tests/test_final.py checks this against the real imports).
# Every other file in src/ (DTW, test evaluation, selection scripts) counts as evaluation code.
TRAINING_CODE = ("__init__.py", "check_aistpp.py", "cnn.py", "evaluate.py", "final.py",
                 "mlp_numpy.py", "pipeline.py", "qc.py", "representation.py", "train.py")


# ---------- provenance and safe saving ----------

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files_sha256(names):
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(name.encode() + b"\0" + (ROOT / "src" / name).read_bytes() + b"\0")
    return h.hexdigest()


def code_sha256():
    """Hash of every source file in src/: changes whenever any code that runs changes."""
    return files_sha256(f.name for f in (ROOT / "src").glob("*.py"))


def code_parts_sha256():
    """(training code, evaluation code) hashes (D20). Kept apart so that the test-evaluation
    code can be added after final training while the code that trained the final models,
    and computes their embeddings, can be shown to be unchanged."""
    names = {f.name for f in (ROOT / "src").glob("*.py")}
    missing = set(TRAINING_CODE) - names
    if missing:
        raise SystemExit(f"Training code missing from src/: {sorted(missing)}")
    return files_sha256(names & set(TRAINING_CODE)), files_sha256(names - set(TRAINING_CODE))


def cache_sha256(part):
    """Hash of the CONTENT of a feature cache (arrays and sequence names), not of the .npz
    file bytes: rebuilding the cache from the same data gives the same hash, while any
    change to a feature value or name gives a different one."""
    path = CACHE / f"{part}.npz"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `python -m src.pipeline` first.")
    c = np.load(path, allow_pickle=False)
    h = hashlib.sha256()
    for key in ("data", "offsets"):
        a = np.ascontiguousarray(c[key])
        h.update(key.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    h.update("\n".join(c["meta"].tolist()).encode())
    return h.hexdigest()


def git_state():
    """(commit SHA, True if src/ or splits/ differ from that commit); (None, None) without git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "splits"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha, bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def torch_version():
    try:
        import torch
        return torch.__version__
    except ImportError:
        return None


def provenance():
    """What a run depends on besides its settings: code, fold file, QC settings (T, vertical
    axis, rotation range) and the cached training/validation features. Reuse is checked
    on all VERSION_KEYS; the commit SHA is recorded so every run can be traced in git."""
    sha, dirty = git_state()
    training_code, evaluation_code = code_parts_sha256()
    return {"git_commit": sha, "git_dirty": dirty, "code_sha256": code_sha256(),
            "training_code_sha256": training_code, "evaluation_code_sha256": evaluation_code,
            "folds_sha256": sha256_file(FOLDS), "qc_stage_b_sha256": sha256_file(QC_B),
            "data_train_sha256": cache_sha256("train"), "data_val_sha256": cache_sha256("val"),
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch_version(), "machine": platform.machine()}


def require_committed(prov):
    """Grid runs must start from committed code, so the recorded commit SHA is exact."""
    if prov["git_commit"] is None:
        raise SystemExit("Not a git repository (or git missing): cannot record the code version.")
    if prov["git_dirty"]:
        raise SystemExit("Uncommitted changes in src/ or splits/. Commit them first, so every "
                         "run records the exact code it used.")


def atomic_write_json(path, obj):
    """Write to a temporary file in the same folder, then rename: a crash or interruption
    never leaves a half-written result, and the old file stays intact until the rename."""
    path = Path(path)
    text = json.dumps(obj, indent=1)                      # fails before any file is touched
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def version_keys(model):
    """The PyTorch version matters only for the PyTorch model."""
    return VERSION_KEYS + (("torch",) if model == "cnn" else ())


def load_run(path, config, prov):
    """Read a saved run and check it belongs to exactly this configuration, code and folds.
    Any difference stops with an explanation instead of mixing runs."""
    path = Path(path)
    try:
        res = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise RuntimeError(f"{path}: unreadable or incomplete run file ({e}). Delete it to re-run.")
    problems = [f"{k}: file has {res.get(k)!r}, expected {config[k]!r}"
                for k in CONFIG_KEYS if res.get(k) != config[k]]
    saved = res.get("provenance", {})
    problems += [f"{k}: file has {saved.get(k)!r}, current is {prov[k]!r}"
                 for k in version_keys(config["model"]) if saved.get(k) != prov.get(k)]
    if problems:
        raise RuntimeError(f"{path} does not match this run:\n  " + "\n  ".join(problems)
                           + "\nMove results/runs/ aside (or delete the file) to re-run from scratch.")
    return res


# ---------- data of one fold ----------

class FoldData:
    def __init__(self, dev, fold_of_seq, fold, T, up_axis):
        self.meta = [tuple(o[:4]) for o in dev]
        self.up_axis = up_axis
        is_val = np.asarray(fold_of_seq) == fold
        self.train_idx = np.flatnonzero(~is_val)
        self.val_idx = np.flatnonzero(is_val)
        self.all_idx = np.arange(len(dev))
        self.mean, self.std, _ = fit_standardisation_6dp([dev[i] for i in self.train_idx])
        self.R = [resample(o[4].astype(np.float64), T) for o in dev]   # canonical, resampled
        self._clean = None
        tree = {}                                        # genre -> choreo -> dancer -> [index]
        for i in self.train_idx:
            _, g, d, c = self.meta[i]
            tree.setdefault(g, {}).setdefault(c, {}).setdefault(d, []).append(int(i))
        self.tree = {g: {c: ds for c, ds in cs.items() if len(ds) >= 2} for g, cs in tree.items()}
        self.tree = {g: cs for g, cs in self.tree.items() if cs}

    def inputs(self, idx, angles=None):
        """Model inputs (len(idx), T*54), float32. angles in radians, training only."""
        rows = []
        for k, i in enumerate(idx):
            x = self.R[i]
            if angles is not None and angles[k] != 0.0:
                x = rotate_features(x, angles[k], self.up_axis)
            rows.append(standardise(x, self.mean, self.std).reshape(-1))
        return np.asarray(rows, dtype=np.float32)

    def clean_inputs(self):
        """Unrotated inputs of every development sequence, computed once (for evaluation)."""
        if self._clean is None:
            self._clean = self.inputs(self.all_idx)
        return self._clean


def load_fold(fold):
    up_axis, T, _ = qc_settings()
    folds = json.loads(FOLDS.read_text())["fold_of_choreography"]
    dev = load_split("val") + load_split("train")
    fold_of_seq = [folds[f"{o[1]}_{o[3]}"] for o in dev]
    return FoldData(dev, fold_of_seq, fold, T, up_axis)


# ---------- sampler, schedule, checkpoint rule ----------

def sample_batch(tree, rng, n_genres=4, n_choreo=4):
    """4 genres x 4 choreographies x 2 dancers, 1 variation each; rows in pairs."""
    genres = sorted(tree)
    idx = []
    for gi in rng.choice(len(genres), size=min(n_genres, len(genres)), replace=False):
        chs = sorted(tree[genres[gi]])
        for ci in rng.choice(len(chs), size=min(n_choreo, len(chs)), replace=False):
            dancers = tree[genres[gi]][chs[ci]]
            names = sorted(dancers)
            for di in rng.choice(len(names), size=2, replace=False):
                variations = dancers[names[di]]
                idx.append(variations[rng.integers(len(variations))])
    return np.array(idx)


def cosine_lr(lr0, step, steps):
    """Cosine decay from lr0 towards 0, no warm-up (as torch CosineAnnealingLR, T_max=steps)."""
    return lr0 * 0.5 * (1 + cos(pi * step / steps))


def is_better(value, best):
    """Strictly better only, so on a tie the earlier checkpoint is kept."""
    return best is None or value > best


# ---------- models ----------

class MLPModel:
    """M1 behind the interface the loop needs: train_step, embed, get_state, device_info."""
    name = "mlp"

    def __init__(self, d_in, rng, lr, weight_decay=WEIGHT_DECAY):
        self.params = init_params(d_in, rng=rng)
        self.opt = Adam(self.params, lr, weight_decay=weight_decay)
        self.device_info = "cpu (NumPy)"

    def train_step(self, X, tau, lr):
        E, cache = forward(self.params, X)
        loss, dE, acc = infonce(E, tau)
        self.opt.step(self.params, backward(self.params, cache, dE), lr)
        return loss, acc

    def embed(self, X):
        E, cache = forward(self.params, X)
        return E, {"dead_relu": dead_relu_share(cache)}

    def get_state(self):
        return {k: v.copy() for k, v in self.params.items()}

    def set_state(self, state):
        self.params.update({k: np.asarray(v, dtype=self.params[k].dtype) for k, v in state.items()})


MODEL_NAMES = ("mlp", "cnn")


def model_class(name):
    """PyTorch is imported only when the CNN is used."""
    if name == "mlp":
        return MLPModel
    if name == "cnn":
        from src.cnn import CNNModel
        return CNNModel
    raise ValueError(f"unknown model {name!r}")


# ---------- evaluation ----------

def full_metrics(per_query):
    """Means of the per-query scores at full precision. Every comparison (checkpoint and
    configuration selection) uses these; rounding happens only when printing."""
    return {"queries": len(per_query["hit1"]),
            "Hit@1": float(per_query["hit1"].mean()), "Hit@5": float(per_query["hit5"].mean()),
            "mAP": float(per_query["ap"].mean()),
            "floor_genre_Hit@1": float(per_query["floor_genre"].mean())}


def retrieval(model, data, q_idx, g_idx):
    """Embed without augmentation; cosine similarity (embeddings are unit length)."""
    clean = data.clean_inputs()
    Eg, info = model.embed(clean[g_idx])
    Eq, _ = model.embed(clean[q_idx])
    r = full_metrics(evaluate(Eq @ Eg.T, [data.meta[i] for i in q_idx],
                              [data.meta[i] for i in g_idx]))
    r.update(info)
    return r


# ---------- one run ----------

def run(data, model_name, lr, tau, rotation_deg, seed, steps, q_idx=None, g_idx=None,
        eval_every=EVAL_EVERY, log=print, schedule_steps=None, final=False):
    """Train one model; evaluate every eval_every steps on (q_idx, g_idx), default
    validation queries vs all development sequences; keep the best checkpoint.
    schedule_steps: length of the cosine schedule (default: steps). Final training (D16)
    keeps the selection-run schedule and stops after the selected number of steps.
    final=True: no validation data remains, so there is no evaluation and the trained
    model itself is returned instead of the best checkpoint."""
    horizon = steps if schedule_steps is None else schedule_steps
    if horizon < steps:
        raise ValueError("schedule_steps must be at least steps")
    q_idx = data.val_idx if q_idx is None else q_idx
    g_idx = data.all_idx if g_idx is None else g_idx
    init_ss, sample_ss, aug_ss = np.random.SeedSequence(seed).spawn(3)
    sample_rng, aug_rng = np.random.default_rng(sample_ss), np.random.default_rng(aug_ss)
    d_in = data.R[0].size
    model = model_class(model_name)(d_in, np.random.default_rng(init_ss), lr, WEIGHT_DECAY)
    a = np.deg2rad(rotation_deg)
    if final:
        eval_every = steps + 1

    curve, losses, accs = [], [], []
    best, best_step, best_state = None, None, None
    t_train = t_eval = 0.0
    for step in range(steps):
        t0 = time.perf_counter()
        idx = sample_batch(data.tree, sample_rng)
        angles = aug_rng.uniform(-a, a, size=len(idx)) if a > 0 else None
        loss, acc = model.train_step(data.inputs(idx, angles), tau, cosine_lr(lr, step, horizon))
        if not np.isfinite(loss):
            raise FloatingPointError(f"loss is {loss} at step {step + 1}")
        losses.append(loss)
        accs.append(acc)
        t_train += time.perf_counter() - t0
        if (step + 1) % eval_every == 0:
            t0 = time.perf_counter()
            r = retrieval(model, data, q_idx, g_idx)
            t_eval += time.perf_counter() - t0
            point = {"step": step + 1, "lr": round(cosine_lr(lr, step, horizon), 8),
                     "train_loss": round(float(np.mean(losses[-eval_every:])), 4),
                     "train_batch_acc": round(float(np.mean(accs[-eval_every:])), 4),
                     **{k: r[k] for k in ("Hit@1", "Hit@5", "mAP")},
                     "dead_relu": round(r["dead_relu"], 4),
                     "floor_genre_Hit@1": r["floor_genre_Hit@1"]}
            curve.append(point)
            if is_better(r["mAP"], best):
                best, best_step, best_state = r["mAP"], step + 1, model.get_state()
            log(f"  step {step + 1:5d}  loss {point['train_loss']:.4f}  batch acc "
                f"{point['train_batch_acc']:.3f}  mAP {r['mAP']:.4f}  Hit@1 {r['Hit@1']:.4f}  "
                f"dead ReLU {point['dead_relu']:.3f}")
    return {"model": model_name, "lr": lr, "tau": tau, "rotation_deg": rotation_deg,
            "seed": seed, "steps": steps, "schedule_steps": horizon,
            "best_step": best_step, "best_mAP": best,
            "best": next((p for p in curve if p["step"] == best_step), None), "curve": curve,
            "minutes_train": round(t_train / 60, 3), "minutes_eval": round(t_eval / 60, 3),
            "device": model.device_info, "numpy": np.__version__,
            "machine": platform.machine()}, (model if final else best_state)


def run_path(model, fold, lr, tau, rotation_deg, seed, steps):
    return RUNS / model / (f"f{fold}_lr{lr:g}_tau{tau:g}_rot{rotation_deg:g}_s{seed}_n{steps}.json")


def run_and_save(data, fold, model, lr, tau, rotation_deg, seed, steps, prov=None, log=print):
    """One real run on fold `fold`; the result and its provenance are written atomically
    to results/runs/."""
    prov = provenance() if prov is None else prov
    res, _ = run(data, model, lr, tau, rotation_deg, seed, steps, log=log)
    res["fold"] = fold
    res["provenance"] = prov
    out = run_path(model, fold, lr, tau, rotation_deg, seed, steps)
    atomic_write_json(out, res)
    return res, out


# ---------- sanity checks (training data only) ----------

def memorise(model_name="mlp", steps=300, lr=1e-3, tau=0.1):
    """One fixed real training batch, no augmentation, constant learning rate."""
    data = load_fold(0)
    idx = sample_batch(data.tree, np.random.default_rng(0))
    X = data.inputs(idx)
    model = model_class(model_name)(X.shape[1], np.random.default_rng(0), lr, WEIGHT_DECAY)
    for step in range(1, steps + 1):
        loss, acc = model.train_step(X, tau, lr)
        if step in (1, 50, 100, 200, steps):
            print(f"  step {step:4d}  loss {loss:.4f}  batch acc {acc:.3f}")
    ok = loss < 0.05 and acc == 1.0
    print(("PASS" if ok else "FAIL") + f"  memorise one real batch: final loss {loss:.4f} "
          f"(< 0.05), batch accuracy {acc:.3f} (= 1)")
    return {"final_loss": round(loss, 6), "final_batch_acc": acc, "pass": ok}


def trial(model_name="mlp", steps=500, lr=1e-3, tau=0.1, rotation_deg=30.0):
    """Fold 0, 500 steps, evaluated on TRAINING data only: 120 training queries against
    all training sequences of the fold. No validation sequence is embedded or scored."""
    data = load_fold(0)
    q_idx = np.sort(np.random.default_rng(2026).choice(data.train_idx, 120, replace=False))
    t0 = time.perf_counter()
    res, _ = run(data, model_name, lr, tau, rotation_deg, 0, steps, q_idx, data.train_idx)
    minutes = (time.perf_counter() - t0) / 60
    c = res["curve"]
    checks = {
        "every loss finite": True,                                   # run() stops otherwise
        "loss falls (last 100 vs first 100 steps)": c[-1]["train_loss"] < c[0]["train_loss"],
        "training retrieval mAP does not fall (step 500 >= step 100 - 0.01)":
            c[-1]["mAP"] >= c[0]["mAP"] - 0.01,
        "training retrieval Hit@1 above twice its genre-only floor":
            c[-1]["Hit@1"] > 2 * c[-1]["floor_genre_Hit@1"],
        "dead ReLU share below 50%": c[-1]["dead_relu"] < 0.5,
    }
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    per_run = (res["minutes_train"] / steps * 4000 + res["minutes_eval"] / len(c) * 40)
    print(f"Time: {minutes:.1f} min for {steps} steps -> about {per_run:.1f} min per "
          f"4,000-step run with 40 evaluations")
    print(f"Estimate for {model_name.upper()}: grid 63 runs + seed confirmation 28 + E1 14 "
          f"= 105 runs, about {105 * per_run / 60:.1f} h (+ final models on 70 choreographies)")
    return {"result": res, "checks": checks, "pass": all(checks.values()),
            "minutes": round(minutes, 2), "estimated_minutes_per_run": round(per_run, 2)}


def sanity_path(model, check):
    return SANITY_DIR / f"sanity_{model}_{check}.json"


def run_sanity(model, check):
    """Run one sanity check and save it with its provenance, also when it fails. A failed
    check ends the command with a non-zero exit code, so nothing downstream continues."""
    prov = provenance()
    res = memorise(model) if check == "memorise" else trial(model)
    res.update({"model": model, "check": check, "provenance": prov})
    out = sanity_path(model, check)
    atomic_write_json(out, res)
    print(f"Saved {out}")
    if res["pass"] is not True:
        raise SystemExit(f"{check} FAILED for {model}: find the cause before any selection run.")
    return res


def require_sanity(model, prov):
    """Model selection starts only if both sanity checks of this model passed on exactly
    the current code, folds, QC settings and feature caches (and PyTorch for the CNN)."""
    for check in SANITY_CHECKS:
        path = sanity_path(model, check)
        rerun = f"run `python -m src.train {check} --model {model}`"
        if not path.exists():
            raise SystemExit(f"{path.name} is missing: {rerun} first.")
        try:
            res = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            raise SystemExit(f"{path.name} is unreadable: {rerun} again.")
        if res.get("model") != model:
            raise SystemExit(f"{path.name} does not record model {model!r}: {rerun} again.")
        if res.get("pass") is not True:
            raise SystemExit(f"{path.name}: the {check} check did not pass, so selection is blocked.")
        saved = res.get("provenance") or {}
        differ = [k for k in version_keys(model) if saved.get(k) != prov.get(k)]
        if differ:
            raise SystemExit(f"{path.name} was produced with different {', '.join(differ)}: "
                             f"{rerun} again on the current code and data.")


# ---------- command line ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("memorise", "trial"):
        s = sub.add_parser(name)
        s.add_argument("--model", default="mlp", choices=MODEL_NAMES)
    r = sub.add_parser("run")
    r.add_argument("--model", default="mlp", choices=MODEL_NAMES)
    r.add_argument("--fold", type=int, required=True)
    r.add_argument("--lr", type=float, required=True)
    r.add_argument("--tau", type=float, required=True)
    r.add_argument("--rotation", type=float, required=True, help="range a in degrees")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--steps", type=int, default=4000)
    args = ap.parse_args()

    if args.cmd in SANITY_CHECKS:
        run_sanity(args.model, args.cmd)
        return
    data = load_fold(args.fold)
    print(f"{args.model} fold {args.fold}: lr {args.lr}, tau {args.tau}, rotation ±{args.rotation}°, "
          f"seed {args.seed}, {args.steps} steps")
    res, out = run_and_save(data, args.fold, args.model, args.lr, args.tau, args.rotation,
                            args.seed, args.steps)
    print(f"Best: step {res['best_step']}, mAP {res['best_mAP']}  ->  saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
