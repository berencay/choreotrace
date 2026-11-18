"""Final models (PROTOCOL.md Amendment A1 item 5, D16) and the final freeze (§7).

  python -m src.final train
      M1 and M2, seeds 0-4, trained on all 70 development choreographies with the settings
      chosen on validation (results/selection_<model>.json, results/e1_<model>.json):
      learning rate, tau, rotation range, final number of steps, and the cosine schedule
      of the selection runs (D16). Standardisation is refitted on all 70 choreographies.
      No validation data remains, so there is no evaluation and no checkpoint choice.
      Weights go to models/ (not in git); results/final_models.json (in git) records
      their SHA-256, the settings, the standardisation and the provenance.
      Pipeline check only: retrieval on 120 development (training) sequences must be
      above twice its genre-only floor, otherwise the command stops.

  python -m src.final freeze
      Writes config/final_config.json; once that file is committed, the test data is
      unlocked (src/pipeline.py). Refuses if the file already exists, if code is
      uncommitted, if results/final_models.json is not committed, if the training code
      differs from the code that trained the final models, or if any model file does not
      match the manifest. Records the training-code and evaluation-code hashes apart (D20).
      After this, no setting and no code may change.

  check_frozen()
      Called by the test evaluation before it reads any test data: the frozen file must be
      committed, and the training code, evaluation code, data and manifest must be exactly
      what it records.
"""
import argparse
import hashlib
import io
import json
from datetime import date

import numpy as np

import src.train as T
from src.pipeline import FINAL_CONFIG, is_committed

SEEDS = (0, 1, 2, 3, 4)
MODELS = ("mlp", "cnn")
MODELS_DIR = T.ROOT / "models"
RESULTS = T.ROOT / "results"
MANIFEST = RESULTS / "final_models.json"
DATA_KEYS = ("folds_sha256", "qc_stage_b_sha256", "data_train_sha256", "data_val_sha256")
EXT = {"mlp": "npz", "cnn": "pt"}


# ---------- settings chosen on validation ----------

def settings(model, prov):
    """Selected settings; refuses if selection or E1 used other folds, QC or features."""
    sel = json.loads((RESULTS / f"selection_{model}.json").read_text())
    e1 = json.loads((RESULTS / f"e1_{model}.json").read_text())
    for name, src in (("selection", sel), ("E1", e1)):
        differ = [k for k in DATA_KEYS if src["provenance"].get(k) != prov[k]]
        if differ:
            raise SystemExit(f"{model} {name} used different {', '.join(differ)}; cannot train final models.")
    if (e1["lr"], e1["tau"]) != (sel["winner"]["lr"], sel["winner"]["tau"]):
        raise SystemExit(f"{model}: E1 was run at other settings than the selection winner.")
    budget = sel["steps"] * (2 if sel["budget_check"]["extended_to_8000"] else 1)
    return {"lr": sel["winner"]["lr"], "tau": sel["winner"]["tau"],
            "rotation_deg": float(e1["chosen_rotation_deg"]), "steps": int(sel["final_steps"]),
            "schedule_steps": int(budget)}


# ---------- saving and loading weights ----------

def to_numpy(state):
    return {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in state.items()}


def weights_sha256(state):
    """Hash of the weight values (not of the file bytes)."""
    h = hashlib.sha256()
    for k, a in sorted(to_numpy(state).items()):
        a = np.ascontiguousarray(a)
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def serialise(model, state):
    buf = io.BytesIO()
    if model == "mlp":
        np.savez(buf, **state)
    else:
        import torch
        torch.save(state, buf)
    return buf.getvalue()


def deserialise(model, blob):
    buf = io.BytesIO(blob)
    if model == "mlp":
        with np.load(buf, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    import torch
    return torch.load(buf, weights_only=True)


def atomic_write_bytes(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)


def build(model, d_in, state):
    """A model object holding the given weights, ready for model.embed()."""
    m = T.model_class(model)(d_in, np.random.default_rng(0), 0.0, T.WEIGHT_DECAY)
    m.set_state(state)
    return m


def load_final(model, seed, d_in, manifest):
    """Load one final model and check its file against the manifest."""
    entry = next(e for e in manifest["models"] if e["model"] == model and e["seed"] == seed)
    blob = (T.ROOT / entry["path"]).read_bytes()
    if hashlib.sha256(blob).hexdigest() != entry["file_sha256"]:
        raise SystemExit(f"{entry['path']} does not match the manifest.")
    return build(model, d_in, deserialise(model, blob))


# ---------- commands ----------

def train_all(models=MODELS, seeds=SEEDS, log=print):
    prov = T.provenance()
    T.require_committed(prov)
    data = T.load_fold(-1)                                   # every development sequence trains
    assert len(data.val_idx) == 0
    q_idx = np.sort(np.random.default_rng(2026).choice(data.all_idx, 120, replace=False))
    entries = []
    for model in models:
        s = settings(model, prov)
        log(f"{model}: lr {s['lr']:g}, tau {s['tau']:g}, rotation ±{s['rotation_deg']:g}°, "
            f"{s['steps']} steps of a {s['schedule_steps']}-step cosine schedule")
        for seed in seeds:
            res, net = T.run(data, model, s["lr"], s["tau"], s["rotation_deg"], seed, s["steps"],
                             schedule_steps=s["schedule_steps"], final=True, log=lambda *_: None)
            check = T.retrieval(net, data, q_idx, data.all_idx)          # training data only
            if not check["Hit@1"] > 2 * check["floor_genre_Hit@1"]:
                raise SystemExit(f"{model} seed {seed}: training retrieval Hit@1 {check['Hit@1']:.3f} "
                                 f"is not above twice its floor; final models not saved.")
            state = net.get_state()
            blob = serialise(model, state)
            path = MODELS_DIR / model / f"seed{seed}.{EXT[model]}"
            atomic_write_bytes(path, blob)
            entries.append({"model": model, "seed": seed, **s,
                            "path": str(path.relative_to(T.ROOT)),
                            "file_sha256": hashlib.sha256(blob).hexdigest(),
                            "weights_sha256": weights_sha256(state),
                            "final_lr": T.cosine_lr(s["lr"], s["steps"] - 1, s["schedule_steps"]),
                            "minutes_train": res["minutes_train"], "device": res["device"],
                            "training_retrieval_sanity_only": {k: check[k] for k in
                                                               ("Hit@1", "mAP", "floor_genre_Hit@1")}})
            log(f"  seed {seed}: saved {path.name}   training-data check: Hit@1 {check['Hit@1']:.3f} "
                f"(floor {check['floor_genre_Hit@1']:.3f})   {res['minutes_train']:.1f} min")
    stats = {"source": "all 70 development choreographies (6 decimals)",
             "mean": data.mean.tolist(), "std": data.std.tolist()}
    stats["sha256"] = hashlib.sha256(json.dumps([stats["mean"], stats["std"]]).encode()).hexdigest()
    manifest = {"label": "final models; no validation data was used for any choice here",
                "provenance": prov, "n_training_sequences": len(data.train_idx),
                "standardisation": stats, "models": entries}
    T.atomic_write_json(MANIFEST, manifest)
    log(f"Saved {MANIFEST.relative_to(T.ROOT)} ({len(entries)} models)")
    return manifest


def freeze():
    if FINAL_CONFIG.exists():
        raise SystemExit(f"{FINAL_CONFIG.relative_to(T.ROOT)} already exists: the configuration is frozen.")
    prov = T.provenance()
    T.require_committed(prov)
    if not is_committed(MANIFEST):
        raise SystemExit(f"Commit {MANIFEST.relative_to(T.ROOT)} first (git add, git commit), so the "
                         "frozen models are recorded in git exactly as they are.")
    manifest = json.loads(MANIFEST.read_text())
    differ = [k for k in DATA_KEYS if manifest["provenance"].get(k) != prov[k]]
    if differ:
        raise SystemExit(f"Final models used different {', '.join(differ)}.")
    trained_with = manifest["provenance"].get("training_code_sha256")
    if trained_with is None:
        raise SystemExit("results/final_models.json has no training-code hash (made before D20): "
                         "run `python -m src.final train` again.")
    if trained_with != prov["training_code_sha256"]:
        raise SystemExit("The training code has changed since the final models were trained "
                         f"(commit {manifest['provenance']['git_commit'][:7]}): "
                         "run `python -m src.final train` again.")
    for e in manifest["models"]:
        path = T.ROOT / e["path"]
        if not path.exists() or T.sha256_file(path) != e["file_sha256"]:
            raise SystemExit(f"{e['path']} is missing or does not match the manifest.")
    dtw = json.loads((RESULTS / "dtw_cv.json").read_text())
    per_model = {}
    for model in MODELS:
        es = [e for e in manifest["models"] if e["model"] == model]
        if sorted(e["seed"] for e in es) != list(SEEDS):
            raise SystemExit(f"{model}: final models for seeds {list(SEEDS)} are required.")
        keys = ("lr", "tau", "rotation_deg", "steps", "schedule_steps")
        per_model[model] = {**{k: es[0][k] for k in keys}, "seeds": list(SEEDS),
                            "files": {str(e["seed"]): {"path": e["path"], "sha256": e["file_sha256"]}
                                      for e in es}}
    config = {"frozen_on": date.today().isoformat(),
              "rule": "Test is evaluated once with exactly these settings. Nothing may change after this file exists.",
              "protocol": "v1 + Amendment A1 (tag protocol-v2) and the deviation log",
              "git_commit": prov["git_commit"], "code_sha256": prov["code_sha256"],
              "final_training_commit": manifest["provenance"]["git_commit"],
              "training_code_sha256": prov["training_code_sha256"],
              "evaluation_code_sha256": prov["evaluation_code_sha256"],
              "data": {k: prov[k] for k in DATA_KEYS},
              "B1_dtw": {"window": dtw["chosen_window"], "fps": 20,
                         "standardisation": "all 70 development choreographies"},
              "M1_mlp": per_model["mlp"], "M2_cnn": per_model["cnn"],
              "standardisation_sha256": manifest["standardisation"]["sha256"],
              "manifest_sha256": T.sha256_file(MANIFEST)}
    T.atomic_write_json(FINAL_CONFIG, config)
    print(f"Frozen: {FINAL_CONFIG.relative_to(T.ROOT)}. Commit it to unlock the test data.")
    return config


def check_frozen():
    """Before the single test run (§7): the frozen configuration is committed, and the
    training code, evaluation code, data and model manifest are exactly what it records.
    Returns the configuration."""
    if not is_committed(FINAL_CONFIG):
        raise SystemExit(f"{FINAL_CONFIG.relative_to(T.ROOT)} is missing or not committed unchanged.")
    config = json.loads(FINAL_CONFIG.read_text())
    prov = T.provenance()
    T.require_committed(prov)
    changed = [k for k in ("training_code_sha256", "evaluation_code_sha256") if prov[k] != config[k]]
    changed += [k for k in DATA_KEYS if prov[k] != config["data"][k]]
    if T.sha256_file(MANIFEST) != config["manifest_sha256"]:
        changed.append("results/final_models.json")
    if changed:
        raise SystemExit(f"Changed since the freeze: {', '.join(changed)}. "
                         "The test is run only with the frozen setup.")
    return config


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("train", "freeze"))
    args = ap.parse_args()
    train_all() if args.command == "train" else freeze()


if __name__ == "__main__":
    main()
